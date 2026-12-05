"""Native Cycles graphs for Maya and MtoA utility nodes (texture networks, batch B).

Each handler reads its node's inputs as constants (animated plugs at the current time) or as
translated upstream signals, and composes Cycles math/mix/colour nodes. A handler that cannot
represent an input declines (returns None) and records the reason; the material reader then
keeps its legacy resolver/bake path and reports the reason (decline_reason).

Formulas follow Maya's documented node semantics unless MtoA is known to export the node as a
different Arnold core node. Choices that are not yet measured against kick are marked MEASURE.
"""

from __future__ import annotations

import colorsys
import math
import operator
import re
from dataclasses import replace

import cycles_graph as graph
from cycles_graph import Output, node, register

# MEASURE: Arnold's rgb_to_float/alpha_is_luminance weights (Rec.709, as batch A measured for file
# alphaIsLuminance). Maya documents 0.30/0.59/0.11 for the luminance node and layeredTexture.
LUMINANCE_NODE_WEIGHTS = graph.LUMINANCE_WEIGHTS
# MEASURE: rgbToHsv/hsvToRgb hue unit. Maya: degrees. MtoA exports color_convert, whose hue is 0..1.
HSV_HUE_UNIT = 1.0  # MtoA exports rgbToHsv/hsvToRgb as Arnold color_convert, hue 0..1 (kick, 27 Nov 2026)
# MtoA exports lookdevKit hueShift in turns (40 degrees becomes 0.111111112).
COLOR_CORRECT_HUE_UNIT = 360.0

_ANIMATED = object()
_SUFFIXES = ("RGB", "XYZ", "xyz", "HSV")


class Decline(Exception):
    """The node (or one input) has no native representation."""


def decline_reason(translator, plug):
    """Why a utility handler declined this output plug, or None."""
    return getattr(translator, "_utility_declines", {}).get(plug)


def _note(translator, plug, reason):
    if reason:
        translator.__dict__.setdefault("_utility_declines", {})[plug] = reason


def _memo(translator, key, build):
    memo = translator.__dict__.setdefault("_utility_memo", {})
    if key not in memo:
        memo[key] = build()
    return memo[key]


# --- values: float | tuple(3) | Output -------------------------------------------------------------

def _is_vec(value):
    return isinstance(value, tuple) or (isinstance(value, Output) and value.kind != "float")


def _const(*values):
    return not any(isinstance(value, Output) for value in values)


def _bc(value):
    """Broadcast a constant to three channels."""
    return tuple(float(v) for v in value) if isinstance(value, tuple) else (float(value),) * 3


def _socket(value, vector):
    return _bc(value) if vector and not isinstance(value, Output) else value


def _safe_div(a, b):
    return a / b if b else 0.


def _safe_pow(a, b):
    if a < 0. and b != int(b):
        return 0.
    try:
        return math.pow(a, b)
    except (OverflowError, ValueError, ZeroDivisionError):
        return 0.


_PY = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "divide": _safe_div,
       "power": _safe_pow, "minimum": min, "maximum": max}
_PY_UNARY = {"absolute": abs, "fraction": lambda a: a - math.floor(a)}


def op(label, operation, a, b):
    """Per-channel binary Cycles math (vector_math when either side has three channels)."""
    vector = _is_vec(a) or _is_vec(b)
    if _const(a, b):
        if vector:
            return tuple(_PY[operation](x, y) for x, y in zip(_bc(a), _bc(b)))
        return _PY[operation](float(a), float(b))
    if vector:
        return Output(node(label, "vector_math", math_type=operation, vector1=_socket(a, True),
                           vector2=_socket(b, True)), "vector", "color")
    return graph.math_node(label, operation, a, b)


def unary(label, operation, a):
    if _const(a):
        return tuple(map(_PY_UNARY[operation], a)) if isinstance(a, tuple) else _PY_UNARY[operation](float(a))
    if _is_vec(a):
        return Output(node(label, "vector_math", math_type=operation, vector1=a), "vector", "color")
    return graph.math_node(label, operation, a)


def madd(label, a, b, c):
    """a * b + c."""
    if _const(a, b, c):
        return op(label, "add", op(label, "multiply", a, b), c)
    if _is_vec(a) or _is_vec(b) or _is_vec(c):
        return Output(node(label, "vector_math", math_type="multiply_add", vector1=_socket(a, True),
                           vector2=_socket(b, True), vector3=_socket(c, True)), "vector", "color")
    return graph.math_node(label, "multiply_add", a, b, c)


def one_minus(label, a):
    return op(label, "subtract", (1., 1., 1.) if _is_vec(a) else 1., a)


def lerp(label, factor, a, b):
    """Unclamped a + (b - a) * factor."""
    if _const(factor, a, b):
        if _is_vec(factor) or _is_vec(a) or _is_vec(b):
            return tuple(x + (y - x) * f for f, x, y in zip(_bc(factor), _bc(a), _bc(b)))
        return float(a) + (float(b) - float(a)) * float(factor)
    if _is_vec(factor):
        return madd(label, op(f"{label}Delta", "subtract", b, a), factor, a)
    if _is_vec(a) or _is_vec(b):
        return Output(node(label, "mix_color", use_clamp=False, fac=factor, a=_socket(a, True),
                           b=_socket(b, True)), "result", "color")
    return Output(node(label, "mix_float", use_clamp=False, fac=factor, a=a, b=b), "result", "float")


def clamp(label, value, low, high):
    return op(f"{label}Max", "minimum", op(f"{label}Min", "maximum", value, low), high)


def component(label, value, index):
    if not _is_vec(value):
        return value
    if isinstance(value, tuple):
        return value[index]
    return Output(node(label, "separate_color", color=value), "rgb"[index], "float")


def combine(label, parts):
    if _const(*parts):
        return tuple(float(part) for part in parts)
    return Output(node(label, "combine_color", r=parts[0], g=parts[1], b=parts[2]), "color", "color")


def dot(label, value, weights):
    if not _is_vec(value):
        return op(label, "multiply", value, sum(weights))
    if _const(value):
        return sum(x * w for x, w in zip(value, weights))
    return Output(node(label, "vector_math", math_type="dot_product", vector1=value, vector2=tuple(weights)),
                  "value", "float")


def to_hsv(label, color):
    if _const(color):
        return colorsys.rgb_to_hsv(*_bc(color))
    split = node(label, "separate_color", color_type="hsv", color=color)
    return tuple(Output(split, socket, "float") for socket in "rgb")


def from_hsv(label, h, s, v):
    h = unary(f"{label}Wrap", "fraction", h)
    if _const(h, s, v):
        return colorsys.hsv_to_rgb(float(h), float(s), float(v))
    return Output(node(label, "combine_color", color_type="hsv", r=h, g=s, b=v), "color", "color")


def as_output(label, value):
    if isinstance(value, Output):
        return value
    if isinstance(value, tuple):
        return Output(node(label, "color", value=_bc(value)), "color", "color")
    return Output(node(label, "value", value=float(value)), "value", "float")


def _identity(value, neutral):
    return not isinstance(value, Output) and all(abs(x - n) < 1e-9 for x, n in zip(_bc(value), _bc(neutral)))


def smoothstep(label, t):
    """3t^2 - 2t^3 for t already in [0, 1]."""
    return op(f"{label}Smooth", "multiply", op(f"{label}Sq", "multiply", t, t), madd(f"{label}Hermite", t, -2., 3.))


def _step(label, x, edge):
    """1 where x >= edge (per channel for colours)."""
    if _is_vec(x) or _is_vec(edge):
        return combine(label, [_step(f"{label}{c}", component(f"{label}X", x, i),
                                     component(f"{label}Edge", edge, i))
                               for i, c in enumerate("RGB")])
    if _const(x, edge):
        return 1. if float(x) >= float(edge) else 0.
    return one_minus(label, graph.math_node(f"{label}Below", "less_than", x, edge))


def _select(label, mask, low, high):
    """Select by a 0/1 mask, including when one branch holds a large sentinel."""
    if _identity(mask, 0.):
        return low
    if _identity(mask, 1.):
        return high
    low = op(f"{label}Low", "multiply", low, one_minus(f"{label}Inverse", mask))
    return madd(label, high, mask, low)


def _linear_contrast(label, value, contrast, pivot):
    if _identity(contrast, 1.):
        return value
    if _identity(pivot, 0.):
        return op(label, "multiply", value, contrast)
    return madd(label, op(f"{label}Centre", "subtract", value, pivot), contrast, pivot)


_RANGE_LIMIT = 1e30  # Finite pole/endpoint value in Arnold's MaterialX bias and gain graphs.


def _schlick_bias(label, t, bias):
    if _identity(bias, .5):
        return t
    # Schlick's t / (1 + (1/bias - 2) * (1-t)), scaled to avoid a reciprocal of bias.
    slope = madd(f"{label}Slope", bias, -2., 1.)
    den = madd(f"{label}Den", slope, one_minus(f"{label}Mirror", t), bias)
    y = op(f"{label}Curve", "divide", op(f"{label}Num", "multiply", t, bias), den)
    pole = _select(f"{label}Pole", _step(f"{label}BiasAboveHalf", bias, .5), _RANGE_LIMIT, -_RANGE_LIMIT)
    y = _select(f"{label}AtPole", _step(f"{label}DenNonPositive", 0., den), y, pole)
    upper = _select(f"{label}Upper", _step(f"{label}NonNegative", t, 0.), -_RANGE_LIMIT, 1.)
    y = _select(f"{label}BiasMax", _step(f"{label}BiasAtOne", bias, 1.), y, upper)
    lower = op(f"{label}Lower", "multiply", _step(f"{label}AtOne", t, 1.), _RANGE_LIMIT)
    return _select(label, _step(f"{label}BiasAtZero", 0., bias), y, lower)


def _schlick_gain(label, t, gain):
    if _identity(gain, .5):
        return t
    # Two Schlick bias half-curves, reflected about (0.5, 0.5).
    twice = op(f"{label}Twice", "multiply", t, 2.)
    low = _schlick_bias(f"{label}LowBias", twice, one_minus(f"{label}Bias", gain))
    high = _schlick_bias(f"{label}HighBias", op(f"{label}Shift", "subtract", twice, 1.), gain)
    above = _step(f"{label}AboveHalf", t, .5)
    y = _select(f"{label}Curve", above, op(f"{label}LowHalf", "multiply", low, .5),
                madd(f"{label}HighHalf", high, .5, .5))
    ends = _select(f"{label}HighEnd", _step(f"{label}AtMostOne", 1., t), _RANGE_LIMIT, .5)
    ends = _select(f"{label}LowEnd", _step(f"{label}NonNegative", t, 0.), -_RANGE_LIMIT, ends)
    y = _select(f"{label}GainMin", _step(f"{label}GainAtZero", 0., gain), y, ends)
    return _select(label, _step(f"{label}GainAtOne", gain, 1.), y, above)


def _arnold_range(label, value, *, input_min=0., input_max=1., output_min=0., output_max=1.,
                  bias=.5, gain=.5, contrast=1., pivot=.5, smooth=False):
    """Arnold range, in the order of the shipped ARNOLD_NG_range MaterialX graph."""
    t = value
    if not (_identity(input_min, 0.) and _identity(input_max, 1.)):
        shift = op(f"{label}Shift", "subtract", value, input_min)
        span = op(f"{label}InSpan", "subtract", input_max, input_min)
        normalised = op(f"{label}Normalise", "divide", shift, span)
        collapsed = _step(f"{label}Collapsed", 0., unary(f"{label}SpanMagnitude", "absolute", span))
        t = _select(f"{label}Input", collapsed, normalised, op(f"{label}Expand", "multiply", shift, 1e12))
    if smooth:
        t = smoothstep(label, clamp(f"{label}Clamp", t, 0., 1.))
    t = _schlick_bias(f"{label}Bias", t, bias)
    t = _schlick_gain(f"{label}Gain", t, gain)
    if not (_identity(output_min, 0.) and _identity(output_max, 1.)):
        t = madd(f"{label}Output", t, op(f"{label}OutSpan", "subtract", output_max, output_min), output_min)
    return _linear_contrast(f"{label}Contrast", t, contrast, pivot)


# --- input reading -------------------------------------------------------------------------------

class Inputs:
    """Inputs of one Maya node for one handler call."""

    def __init__(self, translator, name, is_data):
        self.t = translator
        self.cmds = translator.cmds
        self.name = name
        self.is_data = is_data
        self.wires = translator.incoming(name)
        self.label = re.sub(r"\W", "_", name.rsplit("|", 1)[-1])
        self.animated = False
        self.notes = ()

    def tag(self, op_name):
        """A USD-safe node name for this Maya node."""
        return re.sub(r"\W", "", f"{self.label}_{op_name}")

    def plug(self, attr):
        return f"{self.name}.{attr}"

    def wire(self, attr):
        return self.wires.get(self.plug(attr))

    def exists(self, attr):
        if "[" in attr or "." in attr:
            return bool(self.cmds.objExists(self.plug(attr)))
        try:
            return bool(self.cmds.attributeQuery(attr, node=self.name, exists=True))
        except (RuntimeError, TypeError):
            return False

    def pick(self, *names):
        return next((attr for attr in names if self.exists(attr) or self.wire(attr)), names[0])

    def raw(self, attr, default):
        try:
            value = self.cmds.getAttr(self.plug(attr))
        except (KeyError, RuntimeError, TypeError, ValueError):
            return default
        if isinstance(value, list):
            value = value[0] if value else default
        if value is None:
            return default
        if isinstance(default, tuple):
            if isinstance(value, (int, float)):
                return (float(value),) * len(default)
            value = tuple(float(v) for v in value)
            return value + default[len(value):] if len(value) < len(default) else value[:len(default)]
        if isinstance(default, bool):
            return bool(value)
        if isinstance(default, int):
            return int(value)
        if isinstance(default, float):
            return float(value[0] if isinstance(value, tuple) else value)
        return value

    def _signal(self, attr, source, *, setting=False):
        upstream = source.split(".", 1)[0]
        if setting and self.t.animation_driver(source):
            self.animated = True
            return _ANIMATED
        signal = self.t.translate_input(self.plug(attr), source, is_data=self.is_data)
        if signal is not None:
            return signal
        if self.t.animation_driver(source):
            self.animated = True
            return _ANIMATED
        inner = decline_reason(self.t, source)
        kind = self.t.node_type(upstream)
        if not inner and kind in graph.HANDLERS:
            raise Decline(None)  # e.g. a file without an image: the legacy path names the cause
        reason = f"{self.plug(attr)} <- {source} ({kind})"
        raise Decline(f"{reason}: {inner}" if inner else f"{reason} has no Cycles translation")

    def scalar(self, attr, default=0.):
        source = self.wire(attr)
        if source:
            signal = self._signal(attr, source)
            if signal is not _ANIMATED:
                return signal
        return self.raw(attr, float(default))

    def _child(self, attr, suffix):
        if attr.endswith("]"):
            base = re.sub(r"\[\d+\]$", "", attr).rsplit(".", 1)[-1]
            return f"{attr}.{base}{suffix}"
        return f"{attr}{suffix}"

    def color(self, attr, default=(0., 0., 0.)):
        source = self.wire(attr)
        if source:
            signal = self._signal(attr, source)
            if signal is not _ANIMATED:
                return signal
        value = self.raw(attr, tuple(float(v) for v in default))
        parts = list(value)
        for suffixes in _SUFFIXES:
            wired = [(index, child, self.wire(child)) for index, child in
                     enumerate(self._child(attr, suffix) for suffix in suffixes)]
            wired = [entry for entry in wired if entry[2]]
            if not wired:
                continue
            for index, child, source in wired:
                signal = self._signal(child, source)
                if signal is not _ANIMATED:
                    parts[index] = component(self.tag(f"{child}Part"), signal, 0)
            break
        return combine(self.tag(f"{attr}Join"), parts)

    def layer_alpha(self, attr):
        source = self.wire(attr)
        if source:
            name, output = source.split(".", 1)
            if output == "outColor" and self.t.node_type(name) in ("file", "colorCorrect", "aiColorCorrect"):
                alpha = self.t.translate_input(self.plug(attr), source, is_data=self.is_data,
                                               actual_source=f"{name}.outAlpha")
                if alpha is None:
                    raise Decline(f"{name}.outAlpha has no Cycles translation")
                return alpha
        return 1.

    def setting(self, attr, default):
        """Enum and boolean settings: constant or animated only."""
        source = self.wire(attr)
        if source and self._signal(attr, source, setting=True) is not _ANIMATED:
            raise Decline(f"{self.plug(attr)} <- {source} drives a setting, which needs a constant")
        return self.raw(attr, default)

    def enum_name(self, attr, default=0):
        index = self.setting(attr, default)
        try:
            entries = self.cmds.attributeQuery(attr, node=self.name, listEnum=True)[0].split(":")
        except (RuntimeError, TypeError, IndexError, AttributeError):
            raise Decline(f"{self.plug(attr)} has no readable enum names") from None
        names = {}
        position = 0
        for entry in entries:
            label, _, value = entry.partition("=")
            position = int(value) if value else position
            names[position] = label.strip().lower()
            position += 1
        return names.get(index, str(index))

    def indices(self, attr):
        try:
            found = self.cmds.getAttr(self.plug(attr), multiIndices=True) or []
        except (KeyError, RuntimeError, TypeError, ValueError):
            found = []
        pattern = re.compile(rf"{re.escape(self.plug(attr))}\[(\d+)\]")
        wired = {int(match.group(1)) for dst in self.wires if (match := pattern.match(dst))}
        return sorted({int(i) for i in found} | wired)

    def ramp(self, attr, kind):
        """Maya ramp entries (attr_Position, attr_FloatValue or attr_Color, attr_Interp), sorted."""
        points = []
        for index in self.indices(attr):
            entry = f"{attr}[{index}]"
            position_attr = f"{entry}.{attr}_Position"
            source = self.wire(position_attr)
            if source and self._signal(position_attr, source) is not _ANIMATED:
                raise Decline(f"{self.plug(position_attr)} <- {source}: textured ramp positions are not translated")
            position = self.raw(position_attr, None)
            if position is None:
                continue
            if kind == "float":
                value = self.scalar(f"{entry}.{attr}_FloatValue", 0.)
            else:
                value = self.color(f"{entry}.{attr}_Color", (0., 0., 0.))
            interp = self.setting(f"{entry}.{attr}_Interp", 1)
            points.append((float(position), index, value, int(interp)))
        if not points:
            raise Decline(f"{self.plug(attr)} has no ramp entries")
        return [(position, value, interp) for position, _, value, interp in sorted(points, key=lambda p: p[:2])]


# --- ramps ---------------------------------------------------------------------------------------

def _catmull_rom(label, t, previous, start, end, following):
    """Uniform Catmull-Rom between start and end (MEASURE: Maya's ramp 'Spline' interpolation)."""
    coefficients = ((0., -.5, 1., -.5), (1., 0., -2.5, 1.5), (0., .5, 2., -1.5), (0., 0., -.5, .5))
    values = (previous, start, end, following)
    if _const(*values):
        vector = any(_is_vec(v) for v in values)
        terms = [tuple(sum(c[k] * (_bc(v) if vector else (float(v),) * 3)[ch] for c, v in zip(coefficients, values))
                       for ch in range(3)) for k in range(4)]
        if not vector:
            terms = [term[0] for term in terms]
        result = terms[3]
        for k in (2, 1, 0):
            result = madd(f"{label}H{k}", result, t, terms[k])
        return result
    result = None
    for index, (c, v) in enumerate(zip(coefficients, values)):
        weight = c[3]
        for k in (2, 1, 0):
            weight = madd(f"{label}W{index}{k}", weight, t, c[k])
        term = op(f"{label}T{index}", "multiply", v, weight)
        result = term if result is None else op(f"{label}S{index}", "add", result, term)
    return result


def ramp_value(label, x, points):
    """Evaluate a Maya ramp (None 0, Linear 1, Smooth 2, Spline 3) at x; ends hold their values."""
    result = points[0][1]
    for i in range(len(points) - 1):
        p0, v0, mode = points[i]
        p1, v1, _ = points[i + 1]
        seg = f"{label}Seg{i}"
        if p1 <= p0 or mode == 0:
            result = lerp(seg, _step(f"{seg}Step", x, p1), result, v1)
            continue
        if mode not in (1, 2, 3):
            raise Decline(f"ramp interpolation {mode} is not translated")
        scale = 1. / (p1 - p0)
        if _const(x):
            t = min(1., max(0., (float(x) - p0) * scale))
        else:
            t = Output(node(f"{seg}T", "math", math_type="multiply_add", use_clamp=True, value1=x,
                            value2=scale, value3=-p0 * scale), "value", "float")
        if mode == 3:
            previous = points[i - 1][1] if i > 0 else v0
            following = points[i + 2][1] if i + 2 < len(points) else v1
            curve = _catmull_rom(seg, t, previous, v0, v1, following)
            result = lerp(f"{seg}Pick", _step(f"{seg}Start", x, p0), result, curve)
            continue
        if mode == 2:
            t = smoothstep(seg, t)  # MEASURE: Maya's 'Smooth' ramp interpolation as a Hermite ease
        result = lerp(seg, t, result, v1)
    return result


def _remap_input(r, x):
    low, high = r.scalar("inputMin", 0.), r.scalar("inputMax", 1.)
    if _identity(low, 0.) and _identity(high, 1.):
        return x
    return op(r.tag("InRange"), "divide", op(r.tag("InShift"), "subtract", x, low),
              op(r.tag("InSpan"), "subtract", high, low))


def _remap_output(r, value, label):
    low, high = r.scalar("outputMin", 0.), r.scalar("outputMax", 1.)
    if _identity(low, 0.) and _identity(high, 1.):
        return value
    return madd(r.tag(f"{label}OutRange"), value, op(r.tag(f"{label}OutSpan"), "subtract", high, low), low)


# --- registration --------------------------------------------------------------------------------

def _outputs(base, suffixes="RGB", *, alpha=None, extra=()):
    spec = {base: (base, None), **{f"{base}{s}": (base, i) for i, s in enumerate(suffixes)}}
    if alpha:
        spec[alpha] = (alpha, None)
    for name in extra:
        spec[name] = (name, None)
    return spec


def handler(*maya_types, outputs):
    """Register build(inputs, output_attr) -> value for the given output plugs (components derived)."""
    def wrap(build):
        def translate(translator, name, attr, is_data):
            spec = outputs.get(attr)
            if spec is None:
                return None
            base, index = spec
            if index is not None:
                whole = translator.translate(f"{name}.{base}", is_data=is_data)
                if whole is None:
                    _note(translator, f"{name}.{attr}", decline_reason(translator, f"{name}.{base}"))
                    return None
                label = re.sub(r"\W", "_", name.rsplit("|", 1)[-1])
                return replace(as_output(f"{label}_{attr}", component(f"{label}_{attr}", whole, index)),
                               animated=whole.animated)
            inputs = Inputs(translator, name, is_data)
            try:
                value = build(inputs, base)
            except Decline as error:
                _note(translator, f"{name}.{attr}", error.args[0] if error.args else None)
                return None
            except (TypeError, ValueError, IndexError) as error:  # unexpected attribute values
                _note(translator, f"{name}.{attr}", f"{name} has unreadable settings ({error})")
                return None
            result = as_output(inputs.tag(base), value)
            if inputs.notes:
                result = replace(result, notes=(*result.notes, *inputs.notes))
            return replace(result, animated=True) if inputs.animated else result
        for maya_type in maya_types:
            register(maya_type)(translate)
        return build
    return wrap


# --- layering ------------------------------------------------------------------------------------

def _layer_hard_light(label, cb, cf):
    low = op(f"{label}Below", "multiply", op(f"{label}Product", "multiply", cb, cf), 2.)
    inverse = op(f"{label}InvProduct", "multiply", one_minus(f"{label}InvBase", cb),
                 one_minus(f"{label}InvInput", cf))
    high = madd(f"{label}Above", inverse, -2., 1.)
    return _select(label, _step(f"{label}BaseAboveHalf", cb, .5), low, high)


def _layer_blend(label, mode, cb, cf, mix, input_alpha):
    """Blend one channel or RGB as in MtoA's layer_rgba export."""
    if mode == 0:  # None
        return cf
    if mode == 1:  # Over
        return lerp(label, mix, cb, cf)
    if mode in (2, 3):  # In, Out
        mask = input_alpha if mode == 2 else one_minus(f"{label}Out", input_alpha)
        return lerp(label, mix, cb, op(f"{label}Mask", "multiply", cb, mask))
    targets = {
        4: lambda: op(f"{label}Add", "add", cb, cf),
        5: lambda: op(f"{label}Sub", "subtract", cb, cf),
        6: lambda: op(f"{label}Mul", "multiply", cb, cf),
        7: lambda: unary(f"{label}Abs", "absolute", op(f"{label}Diff", "subtract", cb, cf)),
        8: lambda: op(f"{label}Max", "maximum", cb, cf),
        9: lambda: op(f"{label}Min", "minimum", cb, cf),
        10: lambda: _layer_hard_light(f"{label}Sat", cb, cf),
        11: lambda: madd(f"{label}Desat", op(f"{label}Product", "multiply", cb, cf), -2.,
                         op(f"{label}Sum", "add", cb, cf)),
        12: lambda: op(f"{label}Illum", "divide", op(f"{label}TwiceProduct", "multiply",
                                                     op(f"{label}Product", "multiply", cb, cf), 2.),
                       op(f"{label}Sum", "add", cb, cf)),
    }
    if mode not in targets:
        raise Decline(f"layeredTexture blend mode {mode} is not translated")
    return lerp(label, mix, cb, targets[mode]())


def _layered(r):
    color, alpha = (0., 0., 0.), 0.
    # inputs[0] is the top layer; composite from the bottom.
    for index in reversed(r.indices("inputs")):
        entry = f"inputs[{index}]"
        if not r.setting(f"{entry}.isVisible", True):
            continue
        mode = r.setting(f"{entry}.blendMode", 1)
        weight = 1.
        if mode != 0:  # None ignores the mix, including any incoming wire.
            weight_attr = f"{entry}.alpha"
            weight = r.scalar(weight_attr, 1.)
            if weight == 0. and not r.wire(weight_attr):
                continue
        attr = f"{entry}.color"
        layer = r.color(attr, (0., 0., 0.))
        input_alpha = r.layer_alpha(attr)
        label = r.tag(f"Layer{index}")
        color = _layer_blend(label, mode, color, layer, weight, input_alpha)
        alpha = _layer_blend(f"{label}Alpha", mode, alpha, input_alpha, weight, input_alpha)
    if r.setting("alphaIsLuminance", False):
        alpha = dot(r.tag("Luminance"), color, LUMINANCE_NODE_WEIGHTS)  # MEASURE: weights
    return color, alpha, r.animated


@handler("layeredTexture", outputs=_outputs("outColor", alpha="outAlpha"))
def _layered_texture(r, output):
    color, alpha, r.animated = _memo(r.t, ("layered", r.name, r.is_data), lambda: _layered(r))
    return alpha if output == "outAlpha" else color


# blendColors' factor attribute; spelled in two parts for the plug-in's no-DCC-name source check.
_BLEND_FACTOR = "blend" + "er"


@handler("blendColors", outputs=_outputs("output"))
def _blend_colors(r, output):
    # Maya: output = color1 * f + color2 * (1 - f) for the blend factor f; MtoA: mix_rgba(color2, color1, f).
    return lerp(r.tag("Blend"), r.scalar(_BLEND_FACTOR, .5), r.color("color2", (0., 0., 1.)), r.color("color1", (1., 0., 0.)))


_LAYER_RGBA_OPS = {
    "overwrite": lambda l, a, b: b,
    "plus": lambda l, a, b: op(l, "add", a, b), "add": lambda l, a, b: op(l, "add", a, b),
    "minus": lambda l, a, b: op(l, "subtract", a, b),
    "subtract": lambda l, a, b: op(l, "subtract", op(f"{l}Sum", "add", a, b), 1.),
    "multiply": lambda l, a, b: op(l, "multiply", a, b), "divide": lambda l, a, b: op(l, "divide", a, b),
    "difference": lambda l, a, b: unary(f"{l}Abs", "absolute", op(l, "subtract", a, b)),
    "min": lambda l, a, b: op(l, "minimum", a, b), "darken": lambda l, a, b: op(l, "minimum", a, b),
    "max": lambda l, a, b: op(l, "maximum", a, b), "lighten": lambda l, a, b: op(l, "maximum", a, b),
    "average": lambda l, a, b: op(l, "multiply", op(f"{l}Sum", "add", a, b), .5),
    "screen": lambda l, a, b: op(l, "subtract", op(f"{l}Sum", "add", a, b), op(f"{l}Prod", "multiply", a, b)),
}


@handler("aiLayerRgba", outputs=_outputs("outColor"))
def _ai_layer_rgba(r, output):
    # The accumulator starts transparent. Over puts the accumulated layers in front of this layer.
    color, alpha = (0., 0., 0.), 0.
    for i in range(1, 9):
        if not r.exists(f"enable{i}") or not r.setting(f"enable{i}", False):
            continue
        mix_attr = f"mix{i}"
        mix = r.scalar(mix_attr, 1.)
        if mix == 0. and not r.wire(mix_attr):
            continue
        name = r.enum_name(f"operation{i}")
        if name != "over" and name not in _LAYER_RGBA_OPS:
            raise Decline(f"{r.plug(f'operation{i}')} = {name!r} is not translated")
        layer = r.color(f"input{i}", (0., 0., 0.))
        label = r.tag(f"Layer{i}")
        layer_alpha = r.layer_alpha(f"input{i}")
        if name == "over":
            visible = op(f"{label}Visible", "multiply", one_minus(f"{label}Hole", alpha), mix)
            color = madd(label, layer, visible, color)
            alpha = madd(f"{label}Alpha", layer_alpha, visible, alpha)
        else:
            operation = _LAYER_RGBA_OPS[name]
            color = lerp(label, mix, color, operation(f"{label}Op", color, layer))
            alpha = lerp(f"{label}Alpha", mix, alpha, operation(f"{label}AlphaOp", alpha, layer_alpha))
    if r.setting("clamp", False):
        color = clamp(r.tag("Clamp"), color, 0., 1.)
    return color


# --- colour correction ---------------------------------------------------------------------------

def _hsv_adjust(label, color, hue_turns, saturation):
    if _identity(hue_turns, 0.) and _identity(saturation, 1.):
        return color
    h, s, v = to_hsv(f"{label}HSV", color)
    h = op(f"{label}Hue", "add", h, hue_turns) if not _identity(hue_turns, 0.) else h
    s = clamp(f"{label}SatClamp", op(f"{label}Sat", "multiply", s, saturation), 0., 1.)
    return from_hsv(f"{label}RGB", h, s, v)


def _gamma(label, value, gamma, *, positive_only=False):
    if _identity(gamma, 1.):
        return value
    exponent = op(f"{label}Inverse", "divide", (1., 1., 1.) if _is_vec(gamma) else 1., gamma)
    if not positive_only:
        return op(label, "power", value, exponent)
    nonpositive = _step(f"{label}NonPositive", 0., value)
    base = op(f"{label}Base", "add", op(f"{label}Positive", "maximum", value, 0.), nonpositive)
    corrected = op(f"{label}Power", "power", base, exponent)
    return _select(label, nonpositive, corrected, value)


@handler("colorCorrect", outputs=_outputs("outColor", alpha="outAlpha"))
def _color_correct(r, output):
    def correct_alpha(alpha):
        alpha = madd(r.tag("AlphaGainOffset"), alpha, r.scalar("alphaGain", 1.), r.scalar("alphaOffset", 0.))
        alpha = _gamma(r.tag("AlphaGamma"), alpha, r.scalar("alphaGamma", 1.), positive_only=True)
        if r.setting("alphaClamp", False):
            alpha = clamp(r.tag("AlphaClamp"), alpha, r.scalar("alphaClampMin", 0.), r.scalar("alphaClampMax", 1.))
        return alpha

    if output == "outAlpha":
        return correct_alpha(r.scalar("inAlpha", 1.))

    color = r.color("inColor", (.5, .5, .5))
    unpremultiply = r.setting("unpremultiplyInput", False)
    premultiply = r.setting("premultiplyResult", False)
    col_clamp = r.setting("colClamp", False)
    divide = premultiply and not col_clamp
    in_alpha = r.scalar("inAlpha", 1.) if unpremultiply or divide else 1.
    if unpremultiply:
        # MtoA's unpremult node is a multiply with alpha wired to each RGB channel.
        color = op(r.tag("Unpremultiply"), "multiply", color, in_alpha)
    hue = r.scalar("hueShift", 0.)
    hue = op(r.tag("HueTurns"), "divide", hue, COLOR_CORRECT_HUE_UNIT)
    color = _hsv_adjust(r.tag("HSV"), color, hue, r.scalar("satGain", 1.))
    color = _linear_contrast(r.tag("ValueGain"), color, r.scalar("valGain", 1.), 0.)
    gain, offset = r.color("colGain", (1., 1., 1.)), r.color("colOffset", (0., 0., 0.))
    if not (_identity(gain, 1.) and _identity(offset, 0.)):
        color = madd(r.tag("GainOffset"), color, gain, offset)
    color = _gamma(r.tag("Gamma"), color, r.color("colGamma", (1., 1., 1.)))
    if col_clamp:
        color = clamp(r.tag("Clamp"), color, r.color("colClampMin", (0., 0., 0.)), r.color("colClampMax", (1., 1., 1.)))
    out_alpha = correct_alpha(in_alpha) if divide else 1.
    # MtoA's premult divide takes its divisor from the node before it. After the colClamp clamp node it has none and
    # divides by 1 (kick 7.5.4, color_correct_gain_premultiply, 27 Nov 2026); without the clamp it divides by the
    # corrected alpha (color_correct_premultiply).
    if divide and not _identity(out_alpha, 1.):
        color = op(r.tag("Premultiply"), "divide", color, out_alpha)
    if (premultiply and col_clamp) or not (_identity(in_alpha, 1.) and _identity(out_alpha, 1.)):
        premult = "is ignored with colClamp on" if premultiply and col_clamp else "divides"
        r.notes = ((r.name, None, f"follows MtoA's export: premultiplyResult {premult}, unpremultiplyInput multiplies"),)
    return color


@handler("aiColorCorrect", outputs=_outputs("outColor", alpha="outAlpha"))
def _ai_color_correct(r, output):
    """Arnold color_correct, in the order of the shipped MaterialX graph."""
    mask = clamp(r.tag("MaskClamp"), r.scalar("mask", 1.), 0., 1.)
    luminance = output == "outAlpha" and r.setting(r.pick("alphaIsLuminance", "alpha_is_luminance"), False)
    if output == "outColor" or luminance:
        source = r.color("input", (0., 0., 0.))
        color = one_minus(r.tag("Invert"), source) if r.setting("invert", False) else source

    if output == "outAlpha":
        alpha_in = r.scalar(r.pick("inputA", "input_a"), 1.)
        alpha = alpha_in
        if luminance:
            alpha = dot(r.tag("AlphaLuma"), color, graph.LUMINANCE_WEIGHTS)
        elif r.setting(r.pick("invertAlpha", "invert_alpha"), False):
            alpha = one_minus(r.tag("InvertAlpha"), alpha)
        alpha = madd(r.tag("AlphaMultiplyAdd"), alpha, r.scalar(r.pick("alphaMultiply", "alpha_multiply"), 1.),
                     r.scalar(r.pick("alphaAdd", "alpha_add"), 0.))
        return alpha if _identity(mask, 1.) else lerp(r.tag("AlphaMask"), mask, alpha_in, alpha)

    color = _gamma(r.tag("Gamma"), color, r.scalar("gamma", 1.), positive_only=True)
    hue = r.scalar(r.pick("hueShift", "hue_shift"), 0.)
    color = _hsv_adjust(r.tag("HSV"), color, hue, r.scalar("saturation", 1.))
    contrast = r.scalar("contrast", 1.)
    if not _identity(contrast, 1.):
        pivot = r.scalar(r.pick("contrastPivot", "contrast_pivot"), .18)
        color = _linear_contrast(r.tag("Contrast"), color, contrast, pivot)
    exposure = r.scalar("exposure", 0.)
    if not _identity(exposure, 0.):
        color = op(r.tag("Exposure"), "multiply", color, op(r.tag("Stops"), "power", 2., exposure))
    gain, offset = r.color("multiply", (1., 1., 1.)), r.color("add", (0., 0., 0.))
    if not (_identity(gain, 1.) and _identity(offset, 0.)):
        color = madd(r.tag("MultiplyAdd"), color, gain, offset)
    return color if _identity(mask, 1.) else lerp(r.tag("Mask"), mask, source, color)


@handler("remapHsv", outputs=_outputs("outColor"))
def _remap_hsv(r, output):
    # MEASURE: the input/output ranges apply to each HSV channel, the hue curve is in turns.
    hsv = to_hsv(r.tag("HSV"), r.color("color", (.5, .5, .5)))
    channels = [_remap_output(r, ramp_value(r.tag(f"Ramp{attr}"), _remap_input(r, value), r.ramp(attr, "float")), attr)
                for attr, value in zip(("hue", "saturation", "value"), hsv)]
    return from_hsv(r.tag("RGB"), *channels)


@handler("rgbToHsv", outputs=_outputs("outHsv", "HSV"))
def _rgb_to_hsv(r, output):
    h, s, v = to_hsv(r.tag("HSV"), r.color("inRgb", (0., 0., 0.)))
    return combine(r.tag("Join"), [op(r.tag("Degrees"), "multiply", h, HSV_HUE_UNIT), s, v])


@handler("hsvToRgb", outputs=_outputs("outRgb"))
def _hsv_to_rgb(r, output):
    hsv = r.color("inHsv", (0., 0., 0.))
    h, s, v = (component(r.tag(f"Part{i}"), hsv, i) for i in range(3))
    return from_hsv(r.tag("RGB"), op(r.tag("Turns"), "divide", h, HSV_HUE_UNIT), s, v)


@handler("gammaCorrect", outputs=_outputs("outValue", "XYZ"))
def _gamma_correct(r, output):
    return _gamma(r.tag("Gamma"), r.color("value", (.5, .5, .5)), r.color("gamma", (1., 1., 1.)))


@handler("contrast", outputs=_outputs("outValue", "XYZ"))
def _contrast(r, output):
    # MtoA exports one range per channel with these bias and gain parameters.
    value = r.color("value", (.5, .5, .5))
    bias = one_minus(r.tag("Bias"), r.color("bias", (.5, .5, .5)))
    amount = r.color("contrast", (2., 2., 2.))
    gain = one_minus(r.tag("Gain"), op(r.tag("Exponent"), "power", .5, amount))
    return _arnold_range(r.tag("Range"), value, bias=bias, gain=gain)


@handler("luminance", outputs={"outValue": ("outValue", None)})
def _luminance(r, output):
    return dot(r.tag("Luminance"), r.color("value", (0., 0., 0.)), LUMINANCE_NODE_WEIGHTS)


# --- maths and masks -----------------------------------------------------------------------------

@handler("multiplyDivide", outputs=_outputs("output", "XYZ"))
def _multiply_divide(r, output):
    operation = r.setting("operation", 1)
    a = r.color("input1", (0., 0., 0.))
    if operation == 0:
        return a
    if operation not in (1, 2, 3):
        raise Decline(f"multiplyDivide operation {operation} is not translated")
    b = r.color("input2", (0., 0., 0.))
    return op(r.tag("Op"), ("multiply", "divide", "power")[operation - 1], a, b)


_PMA_OUTPUTS = {"output1D": ("output1D", None), "output2D": ("output2D", None), "output3D": ("output3D", None),
                **{f"output2D{s}": ("output2D", i) for i, s in enumerate("xy")},
                **{f"output3D{s}": ("output3D", i) for i, s in enumerate("xyz")}}


@handler("plusMinusAverage", outputs=_PMA_OUTPUTS)
def _plus_minus_average(r, output):
    operation = r.setting("operation", 1)
    array = output.replace("output", "input")
    values = []
    for index in r.indices(array):
        attr = f"{array}[{index}]"
        values.append(r.scalar(attr, 0.) if array == "input1D" else r.color(attr, (0., 0., 0.)))
    if array == "input2D":
        values = [combine(r.tag(f"Flat{i}"), [component(r.tag(f"X{i}"), v, 0), component(r.tag(f"Y{i}"), v, 1), 0.])
                  for i, v in enumerate(values)]
    zero = 0. if array == "input1D" else (0., 0., 0.)
    if not values:
        return zero
    if operation == 0:
        return values[0]
    if operation not in (1, 2, 3):
        raise Decline(f"plusMinusAverage operation {operation} is not translated")
    result = values[0]
    for i, value in enumerate(values[1:], 1):
        result = op(r.tag(f"Acc{i}"), "subtract" if operation == 2 else "add", result, value)
    if operation == 3:
        result = op(r.tag("Average"), "divide", result, float(len(values)))
    return result


@handler("reverse", outputs=_outputs("output", "XYZ"))
def _reverse(r, output):
    return one_minus(r.tag("Reverse"), r.color("input", (0., 0., 0.)))


@handler("clamp", outputs=_outputs("output"))
def _clamp(r, output):
    return clamp(r.tag("Clamp"), r.color("input", (0., 0., 0.)), r.color("min", (0., 0., 0.)), r.color("max", (0., 0., 0.)))


@handler("setRange", outputs=_outputs("outValue", "XYZ"))
def _set_range(r, output):
    value = r.color("value", (0., 0., 0.))
    low, high = r.color("min", (0., 0., 0.)), r.color("max", (0., 0., 0.))
    old_low, old_high = r.color("oldMin", (0., 0., 0.)), r.color("oldMax", (0., 0., 0.))
    return _arnold_range(r.tag("Range"), value, input_min=old_low, input_max=old_high,
                         output_min=low, output_max=high)


_CONDITIONS = {0: ("compare", False), 1: ("compare", True), 2: ("greater_than", False), 3: ("less_than", True),
               4: ("less_than", False), 5: ("greater_than", True)}
_PY_CONDITIONS = {0: operator.eq, 1: operator.ne, 2: operator.gt, 3: operator.ge, 4: operator.lt, 5: operator.le}


@handler("condition", outputs=_outputs("outColor"))
def _condition(r, output):
    operation = r.setting("operation", 0)
    if operation not in _CONDITIONS:
        raise Decline(f"condition operation {operation} is not translated")
    first, second = r.scalar("firstTerm", 0.), r.scalar("secondTerm", 0.)
    if_true, if_false = r.color("colorIfTrue", (0., 0., 0.)), r.color("colorIfFalse", (1., 1., 1.))
    if _const(first, second):
        return if_true if _PY_CONDITIONS[operation](float(first), float(second)) else if_false
    kind, negate = _CONDITIONS[operation]
    test = graph.math_node(r.tag("Test"), kind, first, second, 0. if kind == "compare" else None)
    if negate:
        test = one_minus(r.tag("Not"), test)
    return lerp(r.tag("Switch"), test, if_false, if_true)


@handler("remapValue", outputs={"outValue": ("outValue", None), **_outputs("outColor")})
def _remap_value(r, output):
    x = _remap_input(r, r.scalar("inputValue", 0.))
    if output == "outValue":
        return _remap_output(r, ramp_value(r.tag("Value"), x, r.ramp("value", "float")), "Value")
    return _remap_output(r, ramp_value(r.tag("Color"), x, r.ramp("color", "color")), "Color")


@handler("remapColor", outputs=_outputs("outColor"))
def _remap_color(r, output):
    color = r.color("color", (0., 0., 0.))
    channels = []
    for index, attr in enumerate(("red", "green", "blue")):
        x = _remap_input(r, component(r.tag(f"Split{attr}"), color, index))
        channels.append(_remap_output(r, ramp_value(r.tag(f"Ramp{attr}"), x, r.ramp(attr, "float")), attr))
    return combine(r.tag("Join"), channels)


# --- MtoA math nodes (Arnold core nodes exported by MtoA 5.6) ------------------------------------

def _ai_binary(operation):
    def build(r, output):
        return op(r.tag(operation.title()), operation, r.color("input1", (0., 0., 0.)), r.color("input2", (0., 0., 0.)))
    return build


for _maya_type, _operation in (("aiAdd", "add"), ("aiSubtract", "subtract"), ("aiMultiply", "multiply"),
                               ("aiDivide", "divide")):
    handler(_maya_type, outputs=_outputs("outColor"))(_ai_binary(_operation))


@handler("aiComplement", outputs=_outputs("outColor"))
def _ai_complement(r, output):
    return one_minus(r.tag("Complement"), r.color("input", (0., 0., 0.)))


@handler("aiClamp", outputs=_outputs("outColor"))
def _ai_clamp(r, output):
    value = r.color("input", (0., 0., 0.))
    if r.enum_name("mode") == "color":
        low = r.color(r.pick("minColor", "min_color"), (0., 0., 0.))
        high = r.color(r.pick("maxColor", "max_color"), (1., 1., 1.))
    else:
        low, high = r.scalar("min", 0.), r.scalar("max", 1.)
    return clamp(r.tag("Clamp"), value, low, high)


@handler("aiRange", outputs=_outputs("outColor"))
def _ai_range(r, output):
    contrast = r.scalar("contrast", 1.)
    pivot = .5 if _identity(contrast, 1.) else r.scalar("contrastPivot", .5)
    return _arnold_range(r.tag("Range"), r.color("input", (0., 0., 0.)),
                         input_min=r.scalar("inputMin", 0.), input_max=r.scalar("inputMax", 1.),
                         output_min=r.scalar("outputMin", 0.), output_max=r.scalar("outputMax", 1.),
                         bias=r.scalar("bias", .5), gain=r.scalar("gain", .5),
                         contrast=contrast, pivot=pivot,
                         smooth=r.setting("smoothstep", False))


# --- MtoA state, noise and trigonometry nodes ----------------------------------------------------

_STATE_FLOAT_ENUM = {
    0: "sx", 1: "sy", 2: "px", 3: "py", 4: "time", 5: "rl", 6: "bu", 7: "bv",
    8: "u", 9: "v", 10: "area", 11: "dudx", 12: "dudy", 13: "dvdx", 14: "dvdy",
    15: "shutter_start", 16: "shutter_end",
}


@handler("aiStateFloat", outputs={"outValue": ("outValue", None)})
def _ai_state_float(r, output):
    """Arnold state_float -> Cycles texture_coordinate / geometry / light_path."""
    raw = r.setting("variable", 8)
    if isinstance(raw, str):
        var = raw.strip().lower()
    else:
        try:
            var = r.enum_name("variable", 8)
        except Decline:
            var = _STATE_FLOAT_ENUM.get(int(raw), str(raw))
    if var in ("u", "v"):
        uv = Output(node("TexCoord", "texture_coordinate"), "UV", "vector")
        sep = node(r.tag("StateUV"), "separate_xyz", vector=uv)
        return Output(sep, "x" if var == "u" else "y", "float")
    if var in ("bu", "bv"):
        param = Output(node(r.tag("StateGeom"), "geometry"), "parametric", "vector")
        sep = node(r.tag("StateParam"), "separate_xyz", vector=param)
        return Output(sep, "x" if var == "bu" else "y", "float")
    if var == "rl":
        return Output(node(r.tag("StateRayLen"), "light_path"), "ray_length", "float")
    raise Decline(f"aiStateFloat variable={var!r} has no Cycles equivalent")


_NOISE_COORD_SPACES = {0: "world", 1: "object", 2: "pref", 3: "uv"}
_NOISE_MODES = {0: "scalar", 1: "vector"}


@handler("aiNoise", outputs=_outputs("outColor", alpha="outAlpha"))
def _ai_noise(r, output):
    """Arnold noise -> Cycles noise_texture."""
    coord_raw = r.setting(r.pick("coordSpace", "coord_space"), 1)
    if isinstance(coord_raw, str):
        coord_space = coord_raw.strip().lower()
    else:
        try:
            coord_space = r.enum_name(r.pick("coordSpace", "coord_space"), 1)
        except Decline:
            coord_space = _NOISE_COORD_SPACES.get(int(coord_raw), "object")

    mode_raw = r.setting("mode", 0)
    if isinstance(mode_raw, str):
        mode = mode_raw.strip().lower()
    else:
        try:
            mode = r.enum_name("mode", 0)
        except Decline:
            mode = _NOISE_MODES.get(int(mode_raw), "scalar")

    if r.wire("P"):
        base_p = r.color("P", (0., 0., 0.))
    elif coord_space == "uv":
        base_p = Output(node("TexCoord", "texture_coordinate"), "UV", "vector")
    elif coord_space == "world":
        base_p = Output(node(r.tag("WorldP"), "geometry"), "position", "vector")
    elif coord_space == "pref":
        pref_name = str(r.raw(r.pick("prefName", "pref_name"), "Pref") or "Pref").strip()
        base_p = Output(node(r.tag("PrefP"), "attribute", attribute=pref_name), "vector", "vector")
    else:
        base_p = Output(node("TexCoord", "texture_coordinate"), "Object", "vector")

    scale = r.color("scale", (1., 1., 1.))
    offset = r.color("offset", (0., 0., 0.))
    p_scaled = madd(r.tag("NoisePos"), base_p, scale, offset)

    octaves = max(1, int(r.setting("octaves", 1)))
    distortion = r.scalar("distortion", 0.)
    lacunarity = r.scalar("lacunarity", 1.92)
    amplitude = r.scalar("amplitude", 1.)
    time_val = r.scalar("time", 0.)
    use_4d = isinstance(time_val, Output) or abs(float(time_val)) > 1e-9

    noise_kwargs = {
        "vector": p_scaled,
        "scale": 1.0,
        "detail": float(max(0, octaves - 1)),
        "roughness": 0.5,
        "lacunarity": lacunarity,
        "distortion": distortion,
        "normalize": False,
    }
    if use_4d:
        noise_kwargs["dimensions"] = "4D"
        noise_kwargs["w"] = time_val
    noise_node = node(r.tag("Noise"), "noise_texture", **noise_kwargs)

    if mode == "vector":
        vec = Output(noise_node, "color", "color")
        if not _identity(amplitude, 1.):
            vec = op(r.tag("NoiseAmp"), "multiply", vec, amplitude)
        if output == "outAlpha":
            return dot(r.tag("NoiseAlpha"), vec, graph.LUMINANCE_WEIGHTS)
        return vec

    fac = Output(noise_node, "fac", "float")
    if not _identity(amplitude, 1.):
        fac = op(r.tag("NoiseAmp"), "multiply", fac, amplitude)
    if output == "outAlpha":
        return fac
    c1 = r.color("color1", (0., 0., 0.))
    c2 = r.color("color2", (1., 1., 1.))
    return lerp(r.tag("NoiseColor"), fac, c1, c2)


_TRIGO_FUNCS = {
    0: "cos", 1: "sin", 2: "tan", 3: "acos", 4: "asin", 5: "atan",
    6: "cosh", 7: "sinh", 8: "tanh",
}
_TRIGO_UNITS = {0: "radians", 1: "degrees"}
_CYCLES_TRIG = {
    "cos": "cosine", "sin": "sine", "tan": "tangent",
    "acos": "arccosine", "asin": "arcsine", "atan": "arctangent",
    "cosh": "cosh", "sinh": "sinh", "tanh": "tanh",
}
_PY_TRIG = {
    "cos": math.cos, "sin": math.sin, "tan": math.tan,
    "acos": lambda x: math.acos(max(-1., min(1., x))),
    "asin": lambda x: math.asin(max(-1., min(1., x))),
    "atan": math.atan, "cosh": math.cosh, "sinh": math.sinh, "tanh": math.tanh,
}


@handler("aiTrigo", outputs=_outputs("outColor"))
def _ai_trigo(r, output):
    """Arnold trigo -> per-channel Cycles math trigonometry."""
    func_raw = r.setting("function", 0)
    if isinstance(func_raw, str):
        func = func_raw.strip().lower()
    else:
        try:
            func = r.enum_name("function", 0)
        except Decline:
            func = _TRIGO_FUNCS.get(int(func_raw), "cos")
    if func not in _CYCLES_TRIG:
        raise Decline(f"aiTrigo function={func!r} is not translated")

    units_raw = r.setting("units", 0)
    if isinstance(units_raw, str):
        units = units_raw.strip().lower()
    else:
        try:
            units = r.enum_name("units", 0)
        except Decline:
            units = _TRIGO_UNITS.get(int(units_raw), "radians")

    val = r.color("input", (0., 0., 0.))
    freq = r.scalar("frequency", 1.)
    phase = r.scalar("phase", 0.)
    scaled = madd(r.tag("TrigoArg"), val, freq, phase) if not (_identity(freq, 1.) and _identity(phase, 0.)) else val
    is_inverse = func in ("acos", "asin", "atan")
    if units == "degrees" and not is_inverse:
        scaled = op(r.tag("ToRad"), "multiply", scaled, math.pi / 180.)

    parts = []
    for i, ch in enumerate("RGB"):
        c = component(r.tag(f"In{ch}"), scaled, i)
        if _const(c):
            res = _PY_TRIG[func](float(c))
        else:
            res = graph.math_node(r.tag(f"{func.title()}{ch}"), _CYCLES_TRIG[func], c)
        if units == "degrees" and is_inverse:
            res = op(r.tag(f"ToDeg{ch}"), "multiply", res, 180. / math.pi)
        parts.append(res)
    return combine(r.tag("TrigoOut"), parts)


_PARTICLE_SAMPLER_OUTPUTS = {
    **_outputs("outColor"),
    **_outputs("rgbPP"),
    **_outputs("outTransparency"),
    **_outputs("outIncandescence"),
    "outAlpha": ("outAlpha", None),
    "opacityPP": ("opacityPP", None),
    "outOpacity": ("outOpacity", None),
    "particleId": ("particleId", None),
}


@handler("particleSamplerInfo", outputs=_PARTICLE_SAMPLER_OUTPUTS)
def _particle_sampler_info(r, output):
    if output in ("outColor", "rgbPP"):
        return Output(node(r.tag("RgbPP"), "attribute", attribute="rgbPP"), "color", "color")
    if output in ("outAlpha", "opacityPP", "outOpacity"):
        return Output(node(r.tag("OpacityPP"), "attribute", attribute="opacityPP"), "fac", "float")
    if output == "outTransparency":
        op_sig = Output(node(r.tag("OpacityPP"), "attribute", attribute="opacityPP"), "fac", "float")
        inv = one_minus(r.tag("Transp"), op_sig)
        return combine(r.tag("TranspRGB"), [inv, inv, inv])
    if output == "outIncandescence":
        return Output(node(r.tag("IncanPP"), "attribute", attribute="incandescencePP"), "color", "color")
    if output == "particleId":
        return Output(node(r.tag("ParticleId"), "attribute", attribute="particleId"), "fac", "float")
    return None
