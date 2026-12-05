"""Translate Maya output plugs into a Cycles graph, independently of USD.

Handlers receive (translator, node, output_attribute, is_data). Return a typed Output,
or None to let the material reader use its existing texture resolver for that socket.
Only the nodes reachable from the material outputs are authored.
"""

from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class TextureSource:
    path: str
    revisions: tuple[tuple[str, int | None, int | None], ...]


@dataclass(frozen=True)
class Node:
    name: str
    id: str
    inputs: tuple[tuple[str, Value], ...]
    filtered_source: TextureSource | None = None
    rendering_space_mismatch: str | None = None


@dataclass(frozen=True)
class Output:
    node: Node
    socket: str
    kind: Literal["color", "float", "vector"]
    animated: bool = False
    file_use: tuple[str, str, str] | None = field(default=None, compare=False, repr=False)
    notes: tuple[tuple[str, str | None, str], ...] = field(default=(), compare=False, repr=False)


Value = Output | float | bool | str | tuple | Path
HANDLERS = {}
SRGB, LINEAR, DATA, OCIO_DEFAULT = "__builtin_srgb", "scene_linear", "data", "default"
LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)
FILE_DEFAULT_COLOR = (.5, .5, .5)
SHADER_BLUR_WARNING = "Moldavite uses the frame's value for animated shader inputs when Arnold shader motion blur is enabled."

_ANIMATION_UTILITIES = {
    "addDoubleLinear", "addMatrix", "angleBetween", "blendColors", "blendTwoAttr", "blendWeighted",
    "choice", "clamp", "composeMatrix", "condition", "decomposeMatrix", "distanceBetween",
    "doubleAngleToDouble", "doubleToDoubleAngle", "floatConstant", "floatMath",
    "multDoubleLinear", "multMatrix", "multiplyDivide",
    "plusMinusAverage", "remapValue", "reverse", "setRange", "timeToUnitConversion",
    "unitConversion", "unitToTimeConversion", "vectorProduct",
}

# Each entry describes the output compound, its component suffixes, the matching
# input compounds, and controls shared by all components.
_ANIMATION_COMPONENTS = {
    "blendColors": ("output", "RGB", ("color1", "color2"), ("blend" + "er",)),
    "clamp": ("output", "RGB", ("input", "min", "max"), ()),
    "condition": ("outColor", "RGB", ("colorIfTrue", "colorIfFalse"), ("operation", "firstTerm", "secondTerm")),
    "multiplyDivide": ("output", "XYZ", ("input1", "input2"), ("operation",)),
    "reverse": ("output", "XYZ", ("input",), ()),
    "setRange": ("outValue", "XYZ", ("value", "min", "max", "oldMin", "oldMax"), ()),
}


def _animation_inputs(kind, output, incoming):
    """Return the incoming plugs that can affect a known utility output."""
    output = output.rsplit(".", 1)[-1]
    if kind in _ANIMATION_COMPONENTS:
        base, suffixes, inputs, shared = _ANIMATION_COMPONENTS[kind]
        if output == base or any(output == base + channel for channel in suffixes):
            suffix = output[len(base):]
            used = {*shared, *inputs, *(attr + channel for attr in inputs for channel in suffix or suffixes)}
            return (src for dst, src in incoming.items() if dst.split(".", 1)[1].rsplit(".", 1)[-1] in used)
    if kind == "plusMinusAverage":
        match = re.fullmatch(r"output(1D|2D[xy]?|3D[xyz]?)", output)
        if match:
            array = "input" + match[1][:2]
            suffix = match[1][2:]
            child = rf"(?:\.{array}{suffix or '[xyz]'})?" if array != "input1D" else ""
            pattern = re.compile(rf"{array}\[\d+\]{child}")
            return (src for dst, src in incoming.items()
                    if (attr := dst.split(".", 1)[1]) == "operation" or pattern.fullmatch(attr))
    if kind == "remapValue" and output in ("outValue", "outColor", "outColorR", "outColorG", "outColorB"):
        common = {"inputValue", "inputMin", "inputMax", "outputMin", "outputMax"}
        ramp = "value" if output == "outValue" else "color"
        unused = {f"color_Color{channel}" for channel in "RGB" if output not in ("outColor", f"outColor{channel}")}
        return (src for dst, src in incoming.items()
                if (attr := dst.split(".", 1)[1]) in common or
                (attr.startswith(f"{ramp}[") and attr.rsplit(".", 1)[-1] not in unused))
    return incoming.values()


def register(maya_type):
    def handler(function):
        HANDLERS[maya_type] = function
        return function
    return handler


def node(name, node_type, **inputs: Value) -> Node:
    """Create a node with USD-compatible socket identifiers and typed connection values."""
    return Node(name, f"cycles:{node_type}", tuple(inputs.items()))


def math_node(name, operation, a, b=None, c=None):
    inputs = {key: value for key, value in zip(("value1", "value2", "value3"), (a, b, c)) if value is not None}
    return Output(node(name, "math", math_type=operation, **inputs), "value", "float")


def mix(name, kind, factor, a, b):
    return Output(node(name, f"mix_{kind}", fac=factor, a=a, b=b), "result", kind)


def _vector_math(name, op, a, b, *, kind="vector", socket="vector"):
    return Output(node(name, "vector_math", math_type=op, vector1=a, vector2=b), socket, kind)


def _mapping(name, uv, *, scale=(1., 1., 1.), location=(0., 0., 0.)):
    return Output(node(name, "mapping", mapping_type="point", scale=scale, location=location, vector=uv),
                  "vector", "vector")


def _rotate(name, uv, radians):
    if radians == 0.:
        return uv
    return Output(node(name, "vector_rotate", rotate_type="z_axis", vector=uv, center=(.5, .5, 0.),
                       angle=radians), "vector", "vector")


def _decode_srgb(rgb):
    encoded = node("FileEncodedRGB", "separate_color", color=rgb)
    linear = {}
    for channel in "rgb":
        value = Output(encoded, channel, "float")
        name = f"FileSRGB{channel.upper()}"
        toe = math_node(f"{name}Toe", "divide", value, 12.92)
        base = math_node(f"{name}Base", "multiply_add", value, 1. / 1.055, .055 / 1.055)
        curve = math_node(f"{name}Curve", "power", base, 2.4)
        above = math_node(f"{name}Above", "greater_than", value, .04045)
        linear[channel] = mix(name, "float", above, toe, curve)
    return Output(node("FileLinearRGB", "combine_color", **linear), "color", "color")


def _decode_gamma(rgb, gamma):
    encoded = node("FileEncodedRGB", "separate_color", color=rgb)
    linear = {}
    for channel in "rgb":
        value = Output(encoded, channel, "float")
        name = f"FileGamma{channel.upper()}"
        positive = math_node(f"{name}Positive", "maximum", value, 0.)
        negative = math_node(f"{name}Negative", "minimum", value, 0.)
        power = math_node(f"{name}Power", "power", positive, gamma)
        linear[channel] = math_node(name, "add", power, negative)
    return Output(node("FileLinearRGB", "combine_color", **linear), "color", "color")


def _decode_acescct(rgb):
    encoded = node("FileEncodedRGB", "separate_color", color=rgb)
    linear = {}
    for channel in "rgb":
        value = Output(encoded, channel, "float")
        name = f"FileACEScct{channel.upper()}"
        offset = math_node(f"{name}Offset", "subtract", value, .0729055341958355)
        toe = math_node(f"{name}Toe", "divide", offset, 10.5402377416545)
        exponent = math_node(f"{name}Exponent", "multiply_add", value, 17.52, -9.72)
        curve = math_node(f"{name}Curve", "power", 2., exponent)
        above = math_node(f"{name}Above", "greater_than", value, .155251141552511)
        linear[channel] = mix(name, "float", above, toe, curve)
    return Output(node("FileLinearRGB", "combine_color", **linear), "color", "color")


def _convert_primaries(rgb, matrix):
    channels = {channel: _vector_math(f"FilePrimaries{channel.upper()}", "dot_product",
                                     rgb, row, kind="float", socket="value")
                for channel, row in zip("rgb", matrix)}
    return Output(node("FileRenderingRGB", "combine_color", **channels), "color", "color")


def shader_blur_enabled(cmds):
    plug = "defaultArnoldRenderOptions.mb_shader_enable"
    return bool(cmds.objExists(plug) and cmds.getAttr(plug))


class Translator:
    """Translate a batch of materials at the current Maya time."""

    def __init__(self, cmds, resolver):
        self.cmds = cmds
        self.resolver = resolver
        self.uv = Output(node("TexCoord", "texture_coordinate"), "UV", "vector")
        # Batch-local caches for Maya reads and shareable file and placement graphs.
        self.node_type = cache(cmds.nodeType)
        self.parent = cache(self._parent)
        self.incoming = cache(self._incoming)
        self.animation_driver = cache(self._animation_driver)
        self._is_shading_type = cache(self._is_shading_type)
        self.udim_tiles = cache(lambda path: tuple(udim_tiles(path)))
        self.rendering_space = cache(self._rendering_space)
        self.ocio_active = cache(self._ocio_active)
        self.placement = cache(self._placement)
        self.file_settings = cache(self._file_settings)
        self.file_signals = cache(self._file_signals)
        self.missing_images = {}  # file node -> (reason, defaultColor) when its image is empty or absent
        self._active = set()
        self.begin_material()
        unit = getattr(cmds, "currentUnit", None)
        self._rotation_to_radians = 1. if unit and unit(query=True, angle=True) in ("rad", "radian") else math.pi / 180.

    def begin_material(self):
        self._outputs = {}

    def _rendering_space(self):
        query = getattr(self.cmds, "colorManagementPrefs", None)
        if query is not None:
            try:
                space = query(query=True, renderingSpaceName=True)
                if isinstance(space, str):
                    return space.strip()
            except (RuntimeError, TypeError):
                pass
        return None

    def _ocio_active(self):
        import cycles_render

        ocio_path, _warning = cycles_render.resolve_maya_ocio_config(self.cmds)
        return bool(ocio_path)

    def translate(self, plug, *, is_data=False):
        key = (plug, is_data)
        if key in self._outputs:
            return self._outputs[key]
        name, _, attr = plug.partition(".")
        if not attr or plug in self._active:
            return None
        handler = HANDLERS.get(self.node_type(name))
        if handler is None:
            self._outputs[key] = None
            return None
        self._active.add(plug)
        try:
            result = handler(self, name, attr, is_data)
            self._outputs[key] = result
            return result
        finally:
            self._active.remove(plug)

    def translate_input(self, dest, source, *, is_data=False, actual_source=None):
        """Record file diagnostics on this use of an output, including shared graphs."""
        signal = self.translate(actual_source or source, is_data=is_data)
        name = source.split(".", 1)[0]
        if signal is not None and self.node_type(name) == "file" and self.file_settings(name) is not None:
            return replace(signal, file_use=(name, dest, source))
        return signal

    def value(self, name, attr, default):
        """Read a plug at the current Maya time, including its evaluated animation value."""
        if not self.cmds.attributeQuery(attr, node=name, exists=True):
            return default
        try:
            value = self.cmds.getAttr(f"{name}.{attr}")
        except (KeyError, RuntimeError, TypeError):
            return default
        value = value[0] if isinstance(value, list) and value else value
        if isinstance(default, tuple) and not isinstance(value, tuple):
            return default
        return value

    def _incoming(self, name):
        plugs = self.cmds.listConnections(name, source=True, destination=False, plugs=True, connections=True,
                                          skipConversionNodes=True) or []
        return dict(sorted(zip(plugs[::2], plugs[1::2])))

    def sources(self, plug, *, children=False):
        name, attr = plug.split(".", 1)
        incoming = self.incoming(name)
        if plug in incoming:
            return (incoming[plug],)
        return tuple(src for dst, src in incoming.items()
                     if self.parent(name, dst.split(".", 1)[1]) == attr) if children else ()

    def _parent(self, name, attr):
        prefix, sep, leaf = attr.rpartition(".")
        try:
            parents = self.cmds.attributeQuery(leaf, node=name, listParent=True) if "[" not in leaf else None
        except RuntimeError:
            return attr
        return prefix + sep + parents[0] if parents else attr

    def _animation_driver(self, plug):
        pending, seen = [plug], set()
        animated = False
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            name, _, output = source.partition(".")
            kind = self.node_type(name)
            driver = kind.startswith("animCurve") or kind in ("expression", "time")
            if not (driver or kind in _ANIMATION_UTILITIES) or self._is_shading_type(kind):
                return False
            animated |= driver
            pending.extend(_animation_inputs(kind, output, self.incoming(name)))
        return animated

    def _is_shading_type(self, kind):
        classify = getattr(self.cmds, "getClassification", None)
        classifications = (classify(kind) or []) if classify else []
        return any(part in ("texture", "shader", "surface", "volume", "displacement")
                   for classification in classifications for part in re.split(r"[:/]", classification))

    def settings(self, name, defaults, *, accept=None):
        """Read constant or time-driven parameters. Decline unsupported DG connections."""
        animated = False
        for dst, src in self.incoming(name).items():
            attr = dst.split(".", 1)[1]
            if attr not in defaults and self.parent(name, attr) not in defaults:
                continue
            if accept and accept(attr, src):
                continue
            if not self.animation_driver(src):
                return None
            animated = True
        return {attr: self.value(name, attr, default) for attr, default in defaults.items()}, animated

    def _placement(self, name, *, placer=None, tiled=False):
        settings = self.settings(name, {**_PLACEMENT_DEFAULTS, **_PLACEMENT_CHILDREN},
                                 accept=lambda attr, src: _placement_link(placer, attr, src))
        if settings is None:
            return None
        values, animated = settings
        # The legacy resolver also reads the individual repeat/offset children. In Maya the
        # compound controls and children describe the same value.
        for attr, children in (("repeatUV", ("repeatU", "repeatV")), ("offset", ("offsetU", "offsetV"))):
            pair = tuple(values.pop(child) for child in children)
            values[attr] = tuple(float(fallback if child is None else child)
                                 for child, fallback in zip(pair, values[attr]))
        linked = set()
        driven = set()
        for dst, src in self.incoming(name).items():
            attr = dst.split(".", 1)[1]
            parent = self.parent(name, attr)
            if _placement_link(placer, attr, src):
                linked.add(attr)
            elif parent in _UV_INPUTS:
                return None
            else:
                driven.add(parent)
        if placer:
            upstream = self.placement(placer, tiled=tiled)
            if upstream is None:
                return None
            # Normal Maya wiring connects matching attributes from the placement node. A file
            # can also carry independent placement settings when an individual wire is absent.
            overrides = {attr: value for attr, value in values.items()
                         if attr not in linked and (attr in driven or value != _PLACEMENT_DEFAULTS[attr])}
            if not overrides:
                return replace(upstream, animated=True) if animated else upstream
            values = {**upstream.values, **overrides}
            animated |= upstream.animated
        return _build_placement(self.uv, values, animated, self._rotation_to_radians, tiled=tiled)

    def uv_noise(self, name, placer):
        """Name authored or connected noise that the placement graph cannot represent."""
        details = set()
        for owner in (name, placer) if placer else (name,):
            connected = False
            for dst, src in self.incoming(owner).items():
                attr = dst.split(".", 1)[1]
                if self.parent(owner, attr) != "noiseUV":
                    continue
                connected = True
                if owner != name or not _placement_link(placer, attr, src):
                    details.add(f"{dst} <- {src} ({self.node_type(src.split('.', 1)[0])})")
            if not connected and any(abs(v) > 1e-6 for v in self.value(owner, "noiseUV", (0., 0.))):
                details.add(f"{owner}.noiseUV")
        return f"Cycles omits UV noise ({', '.join(sorted(details))})" if details else None

    def _file_settings(self, name):
        balance = {}

        def balance_link(attr, src):
            # colorGain/colorOffset (or a channel) driven by a translatable signal, as MtoA's color_correct.
            parent = self.parent(name, attr)
            if parent not in _BALANCE or name in self._balancing:
                return False
            self._balancing.add(name)
            try:
                signal = self.translate_input(f"{name}.{attr}", src)
            finally:
                self._balancing.discard(name)
            if signal is not None:
                balance[attr] = (parent, signal)
            return signal is not None

        self._balancing = getattr(self, "_balancing", set())
        settings = self.settings(name, _FILE_DEFAULTS, accept=balance_link)
        if settings is None:
            return None
        values, animated = settings
        for attr, (parent, signal) in balance.items():
            animated |= signal.animated
            if attr == parent:
                values[parent] = signal
                continue
            current = values[parent]
            parts = list(current) if isinstance(current, tuple) else [
                Output(node(f"File{parent}Part{i}", "separate_color", color=current), c, "float") for i, c in enumerate("rgb")]
            parts[_BALANCE[parent].index(attr)] = signal if signal.kind == "float" else Output(
                node(f"File{attr}Part", "separate_color", color=signal), "r", "float")
            values[parent] = Output(node(f"File{parent}Join", "combine_color", r=parts[0], g=parts[1], b=parts[2]),
                                    "color", "color")
        raw = (values["fileTextureName"] or "").strip()
        if not raw:
            self.missing_images[name] = ("no image (the path is empty)", values["defaultColor"])
            return None
        path = self.resolver._resolve_source(name, raw)
        if not path:
            self.missing_images[name] = ("no image or UDIM tiles at this path", values["defaultColor"])
            return None
        upstream = {src.split(".", 1)[0] for src in self.incoming(name).values()}
        placers = {node for node in upstream if self.node_type(node) == "place2dTexture"}
        if len(placers) > 1:
            return None
        placer = next(iter(placers), None)
        tiles = self.udim_tiles(path) if "<UDIM>" in path else ()
        placement = self.placement(name, placer=placer, tiled=bool(tiles))
        if placement is None:
            return None
        file_has_alpha = getattr(self.resolver, "file_has_alpha", None)
        if file_has_alpha is not None:
            values["fileHasAlpha"] = file_has_alpha(self.cmds, name, path, tiles=tiles)
        else:
            values["fileHasAlpha"] = bool(self.value(name, "fileHasAlpha", False))
        color_space = (values["colorSpace"] or "").strip()
        space_key = color_space.lower()
        ocio_active = self.ocio_active()
        warnings = []
        rendering_space_mismatch = None
        if ocio_active:
            gamma = None
            acescct_decode = False
            matrix = None
            supported = True
            if _FILE_COLOR_SPACES.get(space_key) == DATA:
                space = DATA
            elif color_space:
                space = color_space
            else:
                space = OCIO_DEFAULT if self.resolver._is_file_srgb(name) else LINEAR
        else:
            space = _FILE_COLOR_SPACES.get(space_key)
            gamma = _FILE_GAMMA.get(space_key)
            acescct_decode = space_key == "acescct"
            matrix = _TO_REC709.get(space_key)
            supported = file_space_supported(space_key)
            if not supported:
                warnings.append(f"Cycles uses its fallback image read for unsupported {name}.colorSpace={color_space!r}")
            if space != DATA:
                rendering_space = self.rendering_space()
                if rendering_space and rendering_space.lower() not in _REC709_RENDERING_SPACES:
                    rendering_space_mismatch = rendering_space
                    matrix = None
            if space is None:
                space = LINEAR if gamma or space_key in _TO_REC709 else (
                    SRGB if self.resolver._is_file_srgb(name) else LINEAR)

        ignore_alpha = False
        straight_alpha = False
        if Path(path).suffix.lower() in self.resolver.TGA_SUFFIXES:
            modes = {tile: self.resolver._tga_alpha(path.replace("<UDIM>", str(tile))) for tile in tiles or (None,)}
            ignore_alpha = _alpha_selection(modes, "ignore")
            if values["fileHasAlpha"]:
                straight_alpha = _alpha_selection(modes, "straight")
        elif values["fileHasAlpha"]:
            modes = {tile: self.resolver._has_straight_alpha(path.replace("<UDIM>", str(tile)))
                     for tile in tiles or (None,)}
            straight_alpha = _alpha_selection(modes, True)

        watch_source = gamma is not None or bool(straight_alpha)
        revisions = []
        image_path = path
        if gamma:
            prepared = self.resolver._prepare_gamma(path, tiles, gamma, straight_alpha, revisions=revisions)
            if prepared:
                image_path, gamma, straight_alpha = prepared, None, False
                space = DATA
        if straight_alpha:
            prepared = self.resolver._prepare_associated(path, tiles, straight_alpha, revisions=revisions)
            if prepared:
                image_path, straight_alpha = prepared, False
        texture_source = (TextureSource(path, tuple(revisions) or texture_revisions(path, tiles))
                          if watch_source else None)
        # Preserve stored RGB for shader color math, even if the alpha output is also used.
        # An all-zero TGA alpha (OIIO ignores it for association) still reads as 0: kick kept the RGB and rendered
        # outAlpha 0 (alpha0_tga_alpha, 27 Nov 2026).
        has_alpha = values["fileHasAlpha"] or bool(ignore_alpha)
        if ocio_active:
            data_read = False
            srgb_decode = False
            separate_alpha = False
        else:
            data_read = bool(straight_alpha) or (supported and (
                has_alpha or gamma is not None or acescct_decode or matrix is not None))
            srgb_decode = data_read and space == SRGB
            separate_alpha = has_alpha and not data_read
        return FileSettings(path=path, image_path=image_path, tiles=tiles, space=DATA if data_read else space,
                            srgb_decode=srgb_decode, gamma=gamma, acescct_decode=acescct_decode, matrix=matrix,
                            straight_alpha=straight_alpha,
                            ignore_alpha=ignore_alpha, separate_alpha=separate_alpha,
                            filtered_source=texture_source,
                            values=values, placer=placer, placement=placement,
                            animated=animated or placement.animated, colorspace_warnings=tuple(warnings),
                            rendering_space_mismatch=rendering_space_mismatch,
                            ocio_active=ocio_active, has_alpha=has_alpha)

    def _file_signals(self, name):
        file = self.file_settings(name)
        values, placement = file.values, file.placement
        tile_uv = placement.tile_uv
        inputs = {"filename": Path(file.image_path), "colorspace": file.space}
        channel_packed = (file.ignore_alpha is True) or (file.ocio_active and file.has_alpha and file.space != DATA)
        if channel_packed:
            inputs["alpha_type"] = "channel_packed"  # RGB as stored, alpha as stored
        if file.tiles:
            inputs["tiles"] = file.tiles
        if placement.vector:
            inputs["vector"] = placement.vector
        metadata = {"filtered_source": file.filtered_source, "rendering_space_mismatch": file.rendering_space_mismatch}
        image = replace(node("Tex", "image_texture", **inputs), **metadata)
        rgb = Output(image, "color", "color")
        # Linking Alpha on a fallback color read can make Cycles un-associate its RGB.
        # Keep that read color-only and sample alpha separately as data.
        alpha_image = image
        if file.separate_alpha:
            alpha_image = replace(node("TexAlpha", "image_texture", **{**inputs, "colorspace": DATA}),
                                  **metadata)
        alpha = Output(alpha_image, "alpha", "float")
        if isinstance(file.ignore_alpha, tuple) and not channel_packed:
            packed = replace(node("TexPacked", "image_texture", **{**inputs, "alpha_type": "channel_packed"}),
                             **metadata)
            standard_tile = _missing_udim(tile_uv, file.ignore_alpha)
            rgb = mix("FilePackedTiles", "color", standard_tile, Output(packed, "color", "color"), rgb)
            alpha = mix("FilePackedAlpha", "float", standard_tile, Output(packed, "alpha", "float"), alpha)
        # Approximate association after filtering if a prepared image could not be written.
        if file.straight_alpha:
            associated = _vector_math("FileAssociateRGB", "multiply", rgb, alpha, kind="color")
            rgb = (mix("FileStraightTiles", "color", _missing_udim(tile_uv, file.straight_alpha), associated, rgb)
                   if isinstance(file.straight_alpha, tuple) else associated)
        if file.srgb_decode:
            rgb = _decode_srgb(rgb)
        if file.gamma:
            rgb = _decode_gamma(rgb, file.gamma)
        if file.acescct_decode:
            rgb = _decode_acescct(rgb)
        if file.matrix:
            rgb = _convert_primaries(rgb, file.matrix)
        gain = values["colorGain"]
        gain = gain if isinstance(gain, Output) else tuple(float(g) for g in gain)
        if gain != (1., 1., 1.):
            rgb = _vector_math("FileGain", "multiply", rgb, gain, kind="color")
        if values["exposure"] != 0.:
            rgb = Output(node("FileExposure", "vector_math", math_type="scale", vector1=rgb,
                              scale=2.0 ** float(values["exposure"])), "vector", "color")
        offset = values["colorOffset"]
        offset = offset if isinstance(offset, Output) else tuple(float(v) for v in offset)
        if offset != (0., 0., 0.):
            rgb = _vector_math("FileOffset", "add", rgb, offset, kind="color")
        if values["invert"]:
            rgb = _vector_math("FileInvertRGB", "subtract", (1., 1., 1.), rgb, kind="color")
            alpha = math_node("FileInvertAlpha", "subtract", 1., alpha)
        if values["alphaIsLuminance"]:
            alpha = _vector_math("FileLuminance", "dot_product", rgb, LUMINANCE_WEIGHTS, kind="float", socket="value")
        if values["alphaGain"] != 1.:
            alpha = math_node("FileAlphaGain", "multiply", alpha, float(values["alphaGain"]))
        if values["alphaOffset"] != 0.:
            alpha = math_node("FileAlphaOffset", "add", alpha, float(values["alphaOffset"]))
        rgb, alpha = file_defaults(rgb, alpha, tuple(values["defaultColor"]), placement.outside, file.tiles, tile_uv)
        return rgb, alpha, node("Sep", "separate_color", color=rgb)


_UV_INPUTS = {"uvCoord", "uvFilterSize", "vertexUvOne", "vertexUvTwo", "vertexUvThree", "vertexCameraOne"}
_PLACEMENT_DEFAULTS = {
    "rotateFrame": 0., "translateFrame": (0., 0.), "coverage": (1., 1.), "wrapU": True, "wrapV": True,
    "repeatUV": (1., 1.), "offset": (0., 0.), "stagger": False, "mirrorU": False, "mirrorV": False, "rotateUV": 0.,
}
_PLACEMENT_CHILDREN = dict.fromkeys(("repeatU", "repeatV", "offsetU", "offsetV"))
_FILE_DEFAULTS = {
    "fileTextureName": "", "colorSpace": "", "uvTilingMode": 0,
    "colorGain": (1., 1., 1.), "colorOffset": (0., 0., 0.), "alphaGain": 1., "alphaOffset": 0.,
    "invert": False, "alphaIsLuminance": False, "exposure": 0., "defaultColor": FILE_DEFAULT_COLOR,
}
_BALANCE = {"colorGain": ("colorGainR", "colorGainG", "colorGainB"),
            "colorOffset": ("colorOffsetR", "colorOffsetG", "colorOffsetB")}
_REC709_RENDERING_SPACES = ("scene-linear rec.709-srgb", "linear rec.709 (srgb)", "lin_rec709_scene",
                            "lin_rec709", "lin_srgb")
_FILE_COLOR_SPACES = {
    **dict.fromkeys(("raw", "utility - raw", "data", "non-color"), DATA),
    **dict.fromkeys(("linear", "scene_linear", "scene-linear", "linear srgb", "utility - linear - srgb",
                     *_REC709_RENDERING_SPACES), LINEAR),
    # Maya 2027's default OCIO config names the file sRGB space "sRGB Encoded Rec.709 (sRGB)" (the FBX characters'
    # base colour TGAs, 27 Nov 2026).
    **dict.fromkeys(("srgb", "srgb - texture", "utility - srgb - texture", "srgb encoded rec.709 (srgb)",
                     "srgb_rec709_scene", "srgb_texture", "srgb encoded ap1", "srgb_ap1_scene",
                     "srgb encoded p3-d65", "srgb_p3d65_scene", "srgb_displayp3"), SRGB),
}
_FILE_GAMMA = {
    **dict.fromkeys(("gamma 1.8 encoded rec.709", "g18_rec709_scene", "g18_rec709", "gamma18"), 1.8),
    **dict.fromkeys(("gamma 2.2 encoded rec.709", "g22_rec709_scene", "g22_rec709", "gamma22",
                     "gamma 2.2 / rec.709", "gamma 2.2 encoded ap1", "g22_ap1_scene", "g22_ap1"), 2.2),
    **dict.fromkeys(("gamma 2.4 encoded rec.709", "rec709_display", "gamma24", "rec.1886 / rec.709 video"), 2.4),
    **dict.fromkeys(("adobergb", "gamma 2.2 encoded adobergb", "g22_adobergb_scene"), 563 / 256),
    # Maya2022-default/config.ocio defines this display space with 2.6, unlike sRGB Encoded P3-D65.
    "dci-p3 d65": 2.6,
}
# Maya's default OCIO config uses ACES2065-1 as its reference. These matrices are
# inverse(Rec.709 to reference) @ (input to reference), including white-point adaptation.
_TO_REC709 = {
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
        (1.224940176282, -0.224940176282, 0.),
        (-0.042056954710, 1.042056954710, 0.),
        (-0.019637554590, -0.078636045550, 1.098273600142),
    ),
    "scene-linear adobergb": (
        (1.398355743963, -0.398355743963, 0.),
        (0., 1., 0.),
        (0., -0.042928989294, 1.042928989295),
    ),
    "scene-linear rec.2020": (
        (1.660491002111, -0.587641138791, -0.072849863320),
        (-0.124550474522, 1.132899897126, -0.008349422604),
        (-0.018150763355, -0.100578898008, 1.118729661364),
    ),
}
for _alias, _space in {
    "acescct": "acescg", "lin_ap1_scene": "acescg", "lin_ap1": "acescg", "lin_ap0_scene": "aces2065-1",
    "aces - acescg": "acescg", "srgb encoded ap1": "acescg", "srgb_ap1_scene": "acescg",
    "gamma 2.2 encoded ap1": "acescg", "g22_ap1_scene": "acescg", "g22_ap1": "acescg",
    "lin_p3d65_scene": "scene-linear dci-p3 d65", "lin_displayp3": "scene-linear dci-p3 d65",
    "linear p3-d65": "scene-linear dci-p3 d65", "dci-p3 d65": "scene-linear dci-p3 d65",
    "srgb encoded p3-d65": "scene-linear dci-p3 d65", "srgb_p3d65_scene": "scene-linear dci-p3 d65",
    "srgb_displayp3": "scene-linear dci-p3 d65",
    "lin_adobergb_scene": "scene-linear adobergb", "lin_adobergb": "scene-linear adobergb",
    "linear adobergb": "scene-linear adobergb", "adobergb": "scene-linear adobergb",
    "gamma 2.2 encoded adobergb": "scene-linear adobergb", "g22_adobergb_scene": "scene-linear adobergb",
    "lin_rec2020_scene": "scene-linear rec.2020", "linear rec.2020": "scene-linear rec.2020",
}.items():
    _TO_REC709[_alias] = _TO_REC709[_space]


def file_space_supported(space_key):
    return not space_key or space_key in _FILE_COLOR_SPACES or space_key in _FILE_GAMMA or space_key in _TO_REC709


def _alpha_selection(modes, mode):
    matches = tuple(tile for tile, alpha in modes.items() if alpha == mode)
    return True if len(matches) == len(modes) else matches or False


def _placement_link(placer, attr, source):
    upstream, output = source.split(".", 1)
    return upstream == placer and (output == attr or (attr, output) in {
        ("uvCoord", "outUV"), ("uvFilterSize", "outUvFilterSize"), ("uvFilterSize", "outUVFilterSize"),
    })


@dataclass
class Placement:
    vector: Output | None
    outside: Output | None
    values: dict
    animated: bool
    tile_uv: Output


@dataclass
class FileSettings:
    path: str
    image_path: str
    tiles: tuple[int, ...]
    space: str
    srgb_decode: bool
    gamma: float | None
    acescct_decode: bool
    matrix: tuple | None
    straight_alpha: bool | tuple[int, ...]
    ignore_alpha: bool | tuple[int, ...]
    separate_alpha: bool
    filtered_source: TextureSource | None
    values: dict
    placer: str | None
    placement: Placement
    animated: bool
    colorspace_warnings: tuple[str, ...]
    rendering_space_mismatch: str | None = None
    warning_details: tuple[str, ...] | None = None
    ocio_active: bool = False
    has_alpha: bool = False


def udim_tiles(path: str) -> list[int]:
    """Find actual tiles for the placeholder, even when other digits follow it."""
    if "<UDIM>" not in path:
        return []
    pattern = glob.escape(path).replace("<UDIM>", "[0-9]" * 4)
    tile_path = re.escape(path).replace("<UDIM>", r"([0-9]{4})", 1).replace("<UDIM>", r"\1")
    tiles = set()
    for match in glob.iglob(pattern):
        tile = re.fullmatch(tile_path, match)
        if tile and Path(match).is_file():
            number = int(tile[1])
            if number >= 1001:
                tiles.add(number)
    return sorted(tiles)


def texture_revisions(path, tiles):
    revisions = []
    for tile in tiles if "<UDIM>" in path else (None,):
        filename = path.replace("<UDIM>", str(tile))
        try:
            info = os.stat(filename)
            revisions.append((filename, info.st_mtime_ns, info.st_size))
        except OSError:
            revisions.append((filename, None, None))
    return tuple(revisions)


def _missing_udim(uv, tiles):
    xy = node("UDIMUV", "separate_xyz", vector=uv)
    # A tile covers [u,u+1) × [v,v+1). Bound U before comparing tile IDs so
    # column ten cannot alias column zero of the next row.
    u = math_node("UDIMU", "floor", Output(xy, "x", "float"))
    v = math_node("UDIMV", "floor", Output(xy, "y", "float"))
    tile_id = math_node("UDIMTile", "multiply_add", v, 10., u)
    left = math_node("UDIMLeft", "less_than", u, 0.)
    right = math_node("UDIMRight", "greater_than", u, 9.)
    outside = math_node("UDIMOutside", "maximum", left, right)
    # Collapse consecutive IDs into ranges to keep dense tile sets cheap.
    ranges = []
    for tile in tiles:
        tile -= 1001
        if ranges and tile == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], tile)
        else:
            ranges.append((tile, tile))
    matches = []
    for first, last in ranges:
        if first == last:
            match = math_node("UDIMPresent", "compare", tile_id, float(first), .5)
        else:
            above = math_node("UDIMFirst", "greater_than", tile_id, first - .5)
            below = math_node("UDIMLast", "less_than", tile_id, last + .5)
            match = math_node("UDIMRange", "minimum", above, below)
        matches.append(match)
    # Keep the graph shallow when an atlas has many sparse ranges.
    while len(matches) > 1:
        unions = [math_node("UDIMUnion", "maximum", a, b) for a, b in zip(matches[::2], matches[1::2])]
        if len(matches) % 2:
            unions.append(matches[-1])
        matches = unions
    absent = math_node("UDIMAbsent", "subtract", 1., matches[0])
    return math_node("UDIMMissing", "maximum", absent, outside)


def file_defaults(rgb, alpha, color, outside, tiles, uv):
    if tiles:
        missing = _missing_udim(uv, tiles)
        outside = math_node("FileOutside", "maximum", outside, missing) if outside else missing
    if outside:
        rgb = mix("FileDefaultColor", "color", outside, rgb, color)
        alpha = mix("FileDefaultAlpha", "float", outside, alpha, 0.)
    return rgb, alpha


def _coverage_axis(label, coord, coverage, wrap, *, tiled):
    outside = None
    sample = coord
    if coverage < 1.:
        sample = math_node(f"Wrap{label}", "fraction", coord)
        outside = math_node(f"Coverage{label}", "greater_than", sample, coverage)
    # A UDIM cell's local coordinate is already in [0, 1). For reduced coverage
    # the fraction test above supplies its local bounds. Atlas bounds come from tile lookup.
    if not wrap and not tiled:
        below = math_node(f"Below{label}", "less_than", coord, 0.)
        above = math_node(f"Above{label}", "greater_than", coord, coverage)
        bounds = math_node(f"Bounds{label}", "maximum", below, above)
        outside = math_node(f"Outside{label}", "maximum", outside, bounds) if outside else bounds
    if coverage != 1.:
        sample = math_node(f"Scale{label}", "divide", sample, coverage)
    return sample, outside


def _odd_tile(label, coord):
    remainder = math_node(f"Period{label}", "floored_modulo", coord, 2.)
    even = math_node(f"Even{label}", "less_than", remainder, 1.)
    return math_node(f"Odd{label}", "subtract", 1., even)


def _mirror(label, coord, odd):
    tile = math_node(f"Tile{label}", "floor", coord)
    center_twice = math_node(f"Center{label}", "multiply_add", tile, 2., 1.)
    reflected = math_node(f"Reflect{label}", "subtract", center_twice, coord)
    return mix(f"Mirror{label}", "float", odd, coord, reflected)


def _udim_local_uv(uv, tiles=None):
    xy = node("UDIMRepeatUV", "separate_xyz", vector=uv)
    axes = {}
    for axis in "xy":
        coord = Output(xy, axis, "float")
        coord = math_node(f"UDIMLocal{axis.upper()}", "fraction", coord)
        if tiles is not None:
            coord = math_node(f"UDIMGlobal{axis.upper()}", "add", tiles[axis], coord)
        axes[axis] = coord
    return Output(node("UDIMRepeatUV", "combine_xyz", **axes), "vector", "vector")


def _build_placement(uv, values, animated, rotation_to_radians, *, tiled=False):
    coverage, offset, repeat = (values[key] for key in ("coverage", "offset", "repeatUV"))
    frame_translate = tuple(float(v) for v in values["translateFrame"])
    # MtoA uses the image's own placement for offset and wrap alone. Missing-wrap
    # bounds then apply to the lookup UV. uv_transform tests the frame before repeat/offset.
    uv_transform = (coverage != (1., 1.) or repeat != (1., 1.) or frame_translate != (0., 0.)
                    or any(values[key] for key in ("rotateFrame", "rotateUV", "mirrorU", "mirrorV", "stagger")))
    vector = tile_uv = uv
    tile_axes = None
    if tiled and uv_transform:
        xy = node("UDIMAtlasUV", "separate_xyz", vector=uv)
        tile_axes = {axis: math_node(f"UDIMAtlas{axis.upper()}", "floor", Output(xy, axis, "float")) for axis in "xy"}
        vector = _udim_local_uv(uv)
    if uv_transform:
        vector = _rotate("RotateFrame", vector, values["rotateFrame"] * rotation_to_radians)
        if frame_translate != (0., 0.):
            vector = _vector_math("TranslateFrame", "subtract", vector, (*frame_translate, 0.))
    elif offset != (0., 0.):
        vector = _mapping("Map", vector, location=(*offset, 0.))
        tile_uv = vector  # Offset-only placement is Arnold's image offset, not a uv_transform.
    outside = None
    if coverage != (1., 1.) or (not tiled and not (values["wrapU"] and values["wrapV"])):
        xy = node("FrameUV", "separate_xyz", vector=vector)
        u, outside_u = _coverage_axis("U", Output(xy, "x", "float"), float(coverage[0]), values["wrapU"], tiled=tiled)
        v, outside_v = _coverage_axis("V", Output(xy, "y", "float"), float(coverage[1]), values["wrapV"], tiled=tiled)
        outside = (math_node("Outside", "maximum", outside_u, outside_v)
                   if outside_u and outside_v else outside_u or outside_v)
        if coverage != (1., 1.):
            vector = Output(node("CoveredUV", "combine_xyz", x=u, y=v), "vector", "vector")
    if uv_transform and (repeat != (1., 1.) or offset != (0., 0.)):
        vector = _mapping("Map", vector, scale=(*repeat, 1.), location=(*offset, 0.))
    if values["stagger"] or values["mirrorV"] or values["mirrorU"]:
        xy = node("RepeatUV", "separate_xyz", vector=vector)
        u, v = Output(xy, "x", "float"), Output(xy, "y", "float")
        if values["stagger"] or values["mirrorV"]:
            odd_row = _odd_tile("V", v)
            if values["stagger"]:
                u = math_node("Stagger", "multiply_add", odd_row, .5, u)
            if values["mirrorV"]:
                v = _mirror("V", v, odd_row)
        if values["mirrorU"]:
            u = _mirror("U", u, _odd_tile("U", u))
        vector = Output(node("TileUV", "combine_xyz", x=u, y=v), "vector", "vector")
    vector = _rotate("RotateUV", vector, values["rotateUV"] * rotation_to_radians)
    if tile_axes:
        # Transform the coordinate inside the cell, then restore the original atlas tile.
        vector = _udim_local_uv(vector, tile_axes)
    return Placement(None if vector is uv else vector, outside, values, animated, tile_uv)


@register("place2dTexture")
def place2d_texture(translator, name, attr, is_data):
    if attr != "outUV":
        return None
    placement = translator.placement(name)
    if placement is None:
        return None
    return replace(placement.vector or translator.uv, animated=placement.animated)


_FILE_OUTPUTS = {"outColor": "color", "outColorR": "r", "outColorG": "g", "outColorB": "b", "outAlpha": "alpha",
                 "outTransparency": "color", "outTransparencyR": "r", "outTransparencyG": "g", "outTransparencyB": "b"}


@register("file")
def file_texture(translator, name, attr, is_data):
    channel = _FILE_OUTPUTS.get(attr)
    if channel is None:
        return None
    file = translator.file_settings(name)
    if file is None:
        missing = translator.missing_images.get(name)
        return _missing_image(name, channel, *missing) if missing else None
    rgb, alpha, split = translator.file_signals(name)
    if channel == "color":
        signal = rgb
    elif channel == "alpha":
        signal = alpha
    else:
        signal = Output(split, channel, "float")
    return replace(signal, animated=file.animated)


def _missing_image(name, channel, reason, default):
    """A file node whose image is empty or absent. MtoA exports it with missing_texture_color = (defaultColor, 0),
    so Arnold's shaders see defaultColor and alpha 0 (kick, 30 Nov 2026), as Maya's viewport shows defaultColor."""
    note = ((f"{name}.fileTextureName", None, f"{reason}. Cycles uses the file's defaultColor and alpha 0, as Arnold"),)
    if channel == "alpha":
        return Output(node("FileMissingAlpha", "value", value=0.), "value", "float", notes=note)
    color = tuple(float(c) for c in default)
    if channel == "color":
        return Output(node("FileMissingColor", "color", value=color), "color", "color", notes=note)
    return Output(node("FileMissingChannel", "value", value=color["rgb".index(channel)]), "value", "float",
                  notes=note)


import cycles_graph_utility  # noqa: E402,F401  (registers the utility-node handlers, batch B)
import cycles_graph_procedural  # noqa: E402,F401  (registers ramp, checker, grid and the bump/normal handlers)
import cycles_graph_arnold  # noqa: E402,F401  (registers MtoA aiImage/aiRamp/aiTriplanar/aiUserData/AO/bevel/wireframe)
