"""Verify Maya and MtoA utility texture nodes (texture networks, batch B) against Arnold (mayapy).

The scene is verify_cycles_texture_file's: a top-down grid of unit planes, each with its own
openPBRSurface (specular and coat off), one distant light straight down, direct lighting only.
Every plane builds one utility network on that script's generated Raw test textures (rgba: R a u
ramp, G a v ramp, B a 4x4 checker, A a radial ramp; alt: udim tile 1002, the channels swapped and
B a 2x2 block), so results vary over the plane. Each case sets at least one non-default value that
would visibly fail if Moldavite ignored it. Colour cases drive baseColor; scalar cases drive
geometryOpacity with baseColor white.

Each plane is measured as an 8x8 grid of 3x3 means per channel. SILICA_ARNOLD_REFRESH=1 stores the
grid under verify_cycles_texture_utility in tests/arnold_reference.json. Cycles must match per case
(mean and max absolute difference). The viewport network (read_material + author_networks) must
match the network export_stage wrote. No material may report a Cycles warning, except the three
colorCorrect premultiply cases: each warns exactly once, and that
warning contains "follows MtoA's export". Any other warning still fails.

  mayapy tests/verify_cycles_texture_utility.py [--device CPU|METAL] [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_texture_utility.py [--keep DIR]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
import verify_cycles_texture_file as base
from verify_cycles_final_frame import read

REFERENCE = Path(__file__).stem
PLANE, GAP, PLANE_PX, GAP_PX = base.PLANE, base.GAP, base.PLANE_PX, base.GAP_PX
# The file script's grid is 7 columns. 65 cases need 10 rows.
COLS, ROWS = 7, 10
GRID_W = COLS * PLANE + (COLS - 1) * GAP
GRID_H = ROWS * PLANE + (ROWS - 1) * GAP
WIDTH = int(round(GRID_W * base.PIXELS_PER_UNIT))
HEIGHT = int(round(GRID_H * base.PIXELS_PER_UNIT))
PATCHES, PATCH, INSET = base.PATCHES, base.PATCH, base.INSET
SPP, ARNOLD_AA = base.SPP, base.ARNOLD_AA
# The 27 Nov 2026 kick 7.5.4 file tests measured a worst mean of 0.0014 and a worst max of 0.019.
MEAN_ATOL = 0.005
MAX_ATOL = 0.03
MIN_SPREAD = 0.005  # a missed network is usually a flat colour or a plain texture
UNIT = 1.0  # hue unit of rgbToHsv/hsvToRgb in Arnold color_convert (0..1), Moldavite matches it (HSV_HUE_UNIT)


class Scene:
    """Per-plane node factory. tex(kind) makes one file + place2dTexture per plane and kind."""

    def __init__(self, cmds, textures, name):
        self.cmds, self.textures, self.name = cmds, textures, name
        self.files = {}
        self.count = 0

    def tex(self, kind="rgba", **attrs):
        if kind in self.files and not attrs:
            return self.files[kind]
        cmds = self.cmds
        self.count += 1
        file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"{self.name}File{self.count}")
        place = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{self.name}Place{self.count}")
        cmds.setAttr(f"{file_node}.fileTextureName", str(self.textures[kind]), type="string")
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
        cmds.setAttr(f"{file_node}.colorSpace", base._input_space(cmds, "Raw"), type="string")
        base._set_has_alpha(cmds, file_node, kind != "rgb")
        base._connect_place(cmds, place, file_node)
        for attr, value in attrs.items():
            base._set(cmds, file_node, attr, value)
        if not attrs:
            self.files[kind] = file_node
        return file_node

    def node(self, kind, **attrs):
        self.count += 1
        created = self.cmds.shadingNode(kind, asUtility=True, name=f"{self.name}{kind[0].upper()}{kind[1:]}{self.count}")
        for attr, value in attrs.items():
            base._set(self.cmds, created, attr, value)
        return created

    def wire(self, src, dst):
        self.cmds.connectAttr(src, dst, force=True)

    def enum(self, node, attr, label, *aliases):
        names = self.cmds.attributeQuery(attr, node=node, listEnum=True)[0].split(":")
        wanted = {label.lower(), *(alias.lower() for alias in aliases)}
        index, position = None, 0
        for entry in names:
            name, _, value = entry.partition("=")
            position = int(value) if value else position
            if name.strip().lower() in wanted:
                index = position
            position += 1
        assert index is not None, (node, attr, label, names)
        self.cmds.setAttr(f"{node}.{attr}", index)

    def ramp(self, node, attr, points, kind="float"):
        """Replace a Maya ramp's entries with (position, value, interp) points."""
        cmds = self.cmds
        for index in cmds.getAttr(f"{node}.{attr}", multiIndices=True) or []:
            if index >= len(points):
                cmds.removeMultiInstance(f"{node}.{attr}[{index}]", b=True)
        for index, (position, value, interp) in enumerate(points):
            entry = f"{node}.{attr}[{index}].{attr}"
            cmds.setAttr(f"{entry}_Position", position)
            if kind == "float":
                cmds.setAttr(f"{entry}_FloatValue", value)
            else:
                cmds.setAttr(f"{entry}_Color", *value, type="double3")
            cmds.setAttr(f"{entry}_Interp", interp)

    def pick(self, node, *names):
        return next(name for name in names if self.cmds.attributeQuery(name, node=node, exists=True))


def _layers(s, node, layers):
    """layers: (color plug or tuple, alpha plug or float, blendMode), top first (inputs[0])."""
    for index, (color, alpha, mode) in enumerate(layers):
        entry = f"{node}.inputs[{index}]"
        s.cmds.setAttr(f"{entry}.blendMode", mode)
        s.cmds.setAttr(f"{entry}.isVisible", True)
        if isinstance(color, tuple):
            s.cmds.setAttr(f"{entry}.color", *color, type="double3")
        else:
            s.wire(color, f"{entry}.color")
        if isinstance(alpha, float):
            s.cmds.setAttr(f"{entry}.alpha", alpha)
        else:
            s.wire(alpha, f"{entry}.alpha")


# Maya layeredTexture blend modes. Ramp interpolation is separate: None 0, Linear 1, Smooth 2, Spline 3.
NONE, OVER, IN, OUT, ADD, SUBTRACT, MULTIPLY = 0, 1, 2, 3, 4, 5, 6
DIFFERENCE, LIGHTEN, DARKEN, SATURATE, DESATURATE, ILLUMINATE = 7, 8, 9, 10, 11, 12
LINEAR, SMOOTH, SPLINE, STEP = 1, 2, 3, 0


def layered_multiply_mask(s):
    t = s.node("layeredTexture")
    _layers(s, t, [(f"{s.tex('alt')}.outColor", f"{s.tex()}.outAlpha", MULTIPLY), (f"{s.tex()}.outColor", 1.0, OVER)])
    return f"{t}.outColor"


def layered_over_add(s):
    t = s.node("layeredTexture")
    _layers(s, t, [((1.0, 0.2, 0.0), f"{s.tex()}.outColorB", OVER), (f"{s.tex('alt')}.outColor", 0.5, ADD),
                   (f"{s.tex()}.outColor", 1.0, OVER)])
    return f"{t}.outColor"


def layered_alpha(s):
    t = s.node("layeredTexture")
    _layers(s, t, [((1.0, 1.0, 1.0), f"{s.tex()}.outAlpha", OVER), ((0.5, 0.5, 0.5), f"{s.tex('alt')}.outColorR", OVER)])
    return f"{t}.outAlpha"


def blend_colors(s):
    b = s.node("blendColors", color2=(0.2, 0.4, 0.9))
    s.wire(f"{s.tex()}.outAlpha", f"{b}.blend" + "er")
    s.wire(f"{s.tex()}.outColor", f"{b}.color1")
    return f"{b}.output"


def color_correct_hsv(s):
    # MtoA exports 40 degrees as 0.111111112 turns, HSV saturation 0.5, then pow with exponents (0.5, 1, 2).
    c = s.node("colorCorrect", hueShift=40.0, satGain=0.5, colGamma=(2.0, 1.0, 0.5))
    s.wire(f"{s.tex()}.outColor", f"{c}.inColor")
    return f"{c}.outColor"


def color_correct_saturate(s):
    # The lookdev check on a real character (a character rig) uses saturation above 1 with a hue shift and colGain.
    c = s.node("colorCorrect", hueShift=25.0, satGain=1.3, colGain=(1.1, 0.95, 0.9))
    s.wire(f"{s.tex()}.outColor", f"{c}.inColor")
    return f"{c}.outColor"


def color_correct_gain_premultiply(s):
    # MtoA exports valGain as zero-pivot contrast, then multiply/add and an RGB clamp. After that clamp node the
    # premult divide has no second input (divides by 1), so the connected file alpha does not scale RGB here, unlike
    # color_correct_premultiply without colClamp (kick 7.5.4, 27 Nov 2026). Moldavite copies both and warns.
    c = s.node("colorCorrect", valGain=1.2, colGain=(1.4, 1.0, 0.6), colOffset=(0.05, 0.0, -0.05), colClamp=True,
               colClampMax=(0.8, 0.8, 0.8), premultiplyResult=True)
    s.wire(f"{s.tex()}.outColor", f"{c}.inColor")
    s.wire(f"{s.tex()}.outAlpha", f"{c}.inAlpha")
    return f"{c}.outColor"


def remap_hsv(s):
    r = s.node("remapHsv")
    s.wire(f"{s.tex()}.outColor", f"{r}.color")
    s.ramp(r, "hue", [(0.0, 0.25, LINEAR), (1.0, 1.25, LINEAR)])
    s.ramp(r, "saturation", [(0.0, 0.0, LINEAR), (1.0, 0.5, LINEAR)])
    s.ramp(r, "value", [(0.0, 0.0, LINEAR), (1.0, 1.0, LINEAR)])
    return f"{r}.outColor"


def multiply_divide_divide(s):
    m = s.node("multiplyDivide", operation=2, input2=(2.0, 4.0, 0.5))
    s.wire(f"{s.tex()}.outColor", f"{m}.input1")
    return f"{m}.output"


def multiply_divide_power(s):
    m = s.node("multiplyDivide", operation=3, input2=(2.0, 0.5, 1.0))
    s.wire(f"{s.tex()}.outColor", f"{m}.input1")
    return f"{m}.output"


def plus_minus_average(s):
    p = s.node("plusMinusAverage", operation=3)
    s.wire(f"{s.tex()}.outColor", f"{p}.input3D[0]")
    s.wire(f"{s.tex('alt')}.outColor", f"{p}.input3D[1]")
    s.cmds.setAttr(f"{p}.input3D[2]", 0.3, 0.6, 0.9, type="double3")
    return f"{p}.output3D"


def condition_greater(s):
    c = s.node("condition", operation=2, secondTerm=0.5)
    s.wire(f"{s.tex()}.outColorR", f"{c}.firstTerm")
    s.wire(f"{s.tex()}.outColor", f"{c}.colorIfTrue")
    s.wire(f"{s.tex('alt')}.outColor", f"{c}.colorIfFalse")
    return f"{c}.outColor"


def set_range(s):
    # MtoA exports an Arnold range per channel, which does not clamp (Maya's setRange does). The outputs stay inside
    # 0..1, because Cycles' Principled clamps a negative base colour that Arnold renders as negative light, but leave
    # [min, max] wherever the input leaves [oldMin, oldMax], so a clamp shows.
    r = s.node("setRange", min=(0.3, 0.25, 0.35), max=(0.7, 0.75, 0.65), oldMin=(0.2, 0.2, 0.2), oldMax=(0.8, 0.8, 0.8))
    s.wire(f"{s.tex()}.outColor", f"{r}.value")
    return f"{r}.outValue"


def remap_value_curve(s):
    # MtoA exports the Smooth segment as ramp_float interpolation 2. Run 3 mean beauty error was 0.00038.
    r = s.node("remapValue")
    s.wire(f"{s.tex()}.outColorR", f"{r}.inputValue")
    s.ramp(r, "value", [(0.0, 0.0, LINEAR), (0.5, 0.9, SMOOTH), (1.0, 0.2, LINEAR)])
    return f"{r}.outValue"


def remap_value_spline_range(s):
    # MtoA exports Spline as ramp_float interpolation 3, with range nodes before and after the ramp.
    r = s.node("remapValue", inputMin=0.1, inputMax=0.9, outputMin=0.1, outputMax=0.8)
    s.wire(f"{s.tex()}.outColorG", f"{r}.inputValue")
    s.ramp(r, "value", [(0.0, 0.1, SPLINE), (0.4, 0.8, SPLINE), (0.7, 0.3, SPLINE), (1.0, 1.0, LINEAR)])
    return f"{r}.outValue"


def remap_value_color(s):
    r = s.node("remapValue")
    s.wire(f"{s.tex()}.outColorG", f"{r}.inputValue")
    s.ramp(r, "color", [(0.0, (1.0, 0.0, 0.0), LINEAR), (0.6, (0.0, 1.0, 0.0), SMOOTH), (1.0, (0.0, 0.2, 1.0), LINEAR)],
           kind="color")
    return f"{r}.outColor"


def remap_color(s):
    r = s.node("remapColor")
    s.wire(f"{s.tex()}.outColor", f"{r}.color")
    s.ramp(r, "red", [(0.0, 0.2, LINEAR), (1.0, 0.8, LINEAR)])
    s.ramp(r, "green", [(0.0, 1.0, SMOOTH), (1.0, 0.0, LINEAR)])
    s.ramp(r, "blue", [(0.0, 0.1, STEP), (0.5, 0.9, LINEAR), (1.0, 0.4, LINEAR)])
    return f"{r}.outColor"


def reverse(s):
    r = s.node("reverse")
    s.wire(f"{s.tex()}.outColor", f"{r}.input")
    return f"{r}.output"


def clamp(s):
    c = s.node("clamp", min=(0.2, 0.3, 0.1), max=(0.6, 0.7, 0.5))
    s.wire(f"{s.tex('alt')}.outColor", f"{c}.input")
    return f"{c}.output"


def gamma_correct(s):
    g = s.node("gammaCorrect", gamma=(2.2, 1.0, 0.5))
    s.wire(f"{s.tex()}.outColor", f"{g}.value")
    return f"{g}.outValue"


def luminance(s):
    # MtoA exports rgb_to_float in luminance mode. Moldavite's Rec.709 result had a run 3 mean error of 0.00004.
    n = s.node("luminance")
    s.wire(f"{s.tex('alt')}.outColor", f"{n}.value")
    return f"{n}.outValue"


def contrast(s):
    # MtoA exports bias = 1 - Maya bias and gain = 1 - 0.5**Maya contrast on each Arnold range.
    # Schlick bias followed by mirrored Schlick gain fits the run 3 patches.
    n = s.node("contrast", contrast=(2.0, 1.5, 1.0), bias=(0.5, 0.3, 0.5))
    s.wire(f"{s.tex()}.outColor", f"{n}.value")
    return f"{n}.outValue"


def rgb_to_hsv(s):
    # Arnold's color_convert exports hue in turns. Opacity makes the hue fraction visible.
    n = s.node("rgbToHsv")
    s.wire(f"{s.tex()}.outColor", f"{n}.inRgb")
    m = s.node("multiplyDivide", operation=2, input2=(UNIT, 1.0, 1.0))
    s.wire(f"{n}.outHsvH", f"{m}.input1X")
    return f"{m}.outputX"


def hsv_to_rgb(s):
    n = s.node("hsvToRgb", inHsv=(0.0, 1.0, 1.0))
    m = s.node("multiplyDivide", operation=1, input2=(UNIT, 1.0, 1.0))
    s.wire(f"{s.tex()}.outColorR", f"{m}.input1X")
    s.wire(f"{m}.outputX", f"{n}.inHsvR")  # Maya names the HSV input components R/G/B
    s.wire(f"{s.tex()}.outColorG", f"{n}.inHsvG")
    return f"{n}.outRgb"


def ai_color_correct(s):
    # The kick data match inverse gamma, HSV saturation, then linear contrast about the given pivot.
    c = s.node("aiColorCorrect", gamma=2.0, saturation=0.6, contrast=1.6, contrastPivot=0.4)
    s.wire(f"{s.tex()}.outColor", f"{c}.input")
    return f"{c}.outColor"


def ai_layer_rgba(s):
    # MtoA exports overwrite then multiply at mix 0.6. The mixed multiply had a run 3 mean error of 0.00010.
    n = s.node("aiLayerRgba", enable1=True, enable2=True, mix2=0.6)
    s.enum(n, "operation1", "overwrite")
    s.enum(n, "operation2", "multiply")
    s.wire(f"{s.tex()}.outColor", f"{n}.input1")
    s.wire(f"{s.tex('alt')}.outColor", f"{n}.input2")
    return f"{n}.outColor"


def ai_range(s):
    # The run 3 fit uses unclamped normalisation, Schlick bias, output remap and linear contrast.
    # Arnold's MaterialX graph places optional smoothstep after normalisation and gain after bias.
    n = s.node("aiRange", inputMin=0.1, inputMax=0.9, outputMin=0.2, outputMax=0.8, contrast=1.5, bias=0.3)
    s.wire(f"{s.tex()}.outColor", f"{n}.input")
    return f"{n}.outColor"


def ai_multiply_add(s):
    m = s.node("aiMultiply")
    a = s.node("aiAdd", input2=(0.1, 0.05, 0.0))
    s.wire(f"{s.tex()}.outColor", f"{m}.input1")
    s.wire(f"{s.tex('alt')}.outColor", f"{m}.input2")
    s.wire(f"{m}.outColor", f"{a}.input1")
    return f"{a}.outColor"


def ai_subtract_divide(s):
    d = s.node("aiDivide", input2=(2.0, 2.0, 2.0))
    n = s.node("aiSubtract", input1=(1.0, 1.0, 1.0))
    s.wire(f"{s.tex()}.outColor", f"{d}.input1")
    s.wire(f"{d}.outColor", f"{n}.input2")
    return f"{n}.outColor"


def ai_clamp(s):
    n = s.node("aiClamp")
    s.enum(n, "mode", "color")
    low, high = s.pick(n, "minColor", "min_color"), s.pick(n, "maxColor", "max_color")
    base._set(s.cmds, n, low, (0.2, 0.25, 0.3))
    base._set(s.cmds, n, high, (0.6, 0.7, 0.5))
    s.wire(f"{s.tex()}.outColor", f"{n}.input")
    return f"{n}.outColor"


def file_gain_texture(s):
    # file colorGain from a texture and colorOffsetB from another file's alpha (cycles_graph, batch B item 5).
    f = s.tex("rgba", colorOffset=(0.0, 0.1, 0.0))
    s.wire(f"{s.tex('alt')}.outColor", f"{f}.colorGain")
    s.wire(f"{s.tex('alt')}.outAlpha", f"{f}.colorOffsetB")
    return f"{f}.outColor"


def lookdev_combined(s):
    rgba, alt = s.tex(), s.tex("alt")
    mask = s.node("remapValue")
    s.wire(f"{rgba}.outColorG", f"{mask}.inputValue")
    s.ramp(mask, "value", [(0.0, 0.0, LINEAR), (0.5, 1.0, SMOOTH), (1.0, 0.3, LINEAR)])
    graded = s.node("colorCorrect", hueShift=20.0, satGain=0.4)
    s.wire(f"{rgba}.outColor", f"{graded}.inColor")
    tinted = s.node("multiplyDivide", operation=1, input2=(0.8, 0.6, 0.4))
    s.wire(f"{alt}.outColor", f"{tinted}.input1")
    blend = s.node("blendColors")
    s.wire(f"{mask}.outValue", f"{blend}.blend" + "er")
    s.wire(f"{graded}.outColor", f"{blend}.color1")
    s.wire(f"{tinted}.output", f"{blend}.color2")
    inverse = s.node("reverse")
    s.wire(f"{blend}.output", f"{inverse}.input")
    layered = s.node("layeredTexture")
    _layers(s, layered, [(f"{inverse}.output", f"{rgba}.outAlpha", OVER), (f"{blend}.output", 1.0, OVER)])
    return f"{layered}.outColor"


def ai_layer_rgba_defaults(s):
    # MEASURE: layer 1 stays at the node defaults (enable1 and its operation untouched) with the file on
    # input1; layer 2 is the constant (0.9, 0.9, 0.1) at mix 0.4. Decides whether that default layer
    # contributes the file colour or the stack comes out black.
    n = s.node("aiLayerRgba", enable2=True, input2=(0.9, 0.9, 0.1), mix2=0.4)
    s.wire(f"{s.tex()}.outColor", f"{n}.input1")
    return f"{n}.outColor"


def ai_layer_rgba_minus(s):
    # MEASURED (kick 7.5.4, 27 Nov 2026): layer_rgba "subtract" is accumulated + input - 1, "minus" is
    # accumulated - input (both exact). Layer 1 is the file lifted to 0.3..0.81 (colorGain 0.6, colorOffset 0.3)
    # in overwrite, layer 2 the constant (0.75, 0.85, 0.95) in subtract at mix 1: file - (0.25, 0.15, 0.05) >= 0.05.
    # The operands are asymmetric, so acc - in (negative), in - acc and a channel swap all differ by 0.2 or more.
    n = s.node("aiLayerRgba", enable1=True, enable2=True, mix2=1.0, input2=(0.75, 0.85, 0.95))
    s.enum(n, "operation1", "overwrite")
    s.enum(n, "operation2", "subtract")
    s.wire(f"{s.tex('rgba', colorGain=(0.6, 0.6, 0.6), colorOffset=(0.3, 0.3, 0.3))}.outColor", f"{n}.input1")
    return f"{n}.outColor"


def ai_layer_rgba_divide(s):
    # MEASURE: layer 1 is the file in overwrite and layer 2 divides by (0.3, 0.5, 0.7) at mix 1.
    # Decides accumulated / input versus input / accumulated.
    n = s.node("aiLayerRgba", enable1=True, enable2=True, mix2=1.0, input2=(0.3, 0.5, 0.7))
    s.enum(n, "operation1", "overwrite")
    s.enum(n, "operation2", "divide")
    s.wire(f"{s.tex()}.outColor", f"{n}.input1")
    return f"{n}.outColor"


def layered_alpha_multiply(s):
    # MEASURE: outAlpha of blend mode 6 (multiply), standing in for modes 4-12. Top is a constant at
    # alpha 0.6, bottom is the file at alpha 0.3 in Over. Decides whether the accumulated alpha
    # composites as over, or stays one layer's alpha. Both alphas are constant, so the plane may be flat.
    t = s.node("layeredTexture")
    _layers(s, t, [((0.2, 0.6, 0.9), 0.6, MULTIPLY), (f"{s.tex()}.outColor", 0.3, OVER)])
    return f"{t}.outAlpha"


def layered_alpha_add(s):
    # MEASURE: the same two layers as layered_alpha_multiply with the top in blend mode 4 (add).
    t = s.node("layeredTexture")
    _layers(s, t, [((0.2, 0.6, 0.9), 0.6, ADD), (f"{s.tex()}.outColor", 0.3, OVER)])
    return f"{t}.outAlpha"


def layered_subtract(s):
    # MEASURED (kick 7.5.4, 27 Nov 2026): MtoA exports Maya blend mode 5 (subtract) as layer_rgba "minus",
    # accumulated - input (exact), unlike aiLayerRgba "subtract" (accumulated + input - 1). The top layer is the
    # constant (0.22, 0.12, 0.04) at alpha 1 over the file lifted to 0.3..0.81 (colorGain 0.6, colorOffset 0.3),
    # so the result file - (0.22, 0.12, 0.04) stays >= 0.08 and a swap or the linear-burn reading differ by >= 0.18.
    t = s.node("layeredTexture")
    lifted = s.tex("rgba", colorGain=(0.6, 0.6, 0.6), colorOffset=(0.3, 0.3, 0.3))
    _layers(s, t, [((0.22, 0.12, 0.04), 1.0, SUBTRACT), (f"{lifted}.outColor", 1.0, OVER)])
    return f"{t}.outColor"


# Bottom is (0.3, 0.55, 0.8) at alpha 0.4 in Over, so the accumulated alpha is 0.4. Top is the rgba
# file at layer alpha 0.25. With these values every mode's colour stays >= 0 (Cycles clamps a
# negative base colour).
def _layered_file_on_constant(s, mode):
    t = s.node("layeredTexture")
    _layers(s, t, [(f"{s.tex()}.outColor", 0.25, mode), ((0.3, 0.55, 0.8), 0.4, OVER)])
    return t


def layered_alpha_none(s):
    # MEASURE: outAlpha of None (0). Decides how the accumulated alpha 0.4 combines with the file's
    # alpha at mix 0.25: the file replaces it, it stays 0.4, or the two mix.
    return f"{_layered_file_on_constant(s, NONE)}.outAlpha"


def layered_color_none(s):
    # MEASURE: outColor of None (0), same layers. Decides whether the colour is the file, the
    # accumulated constant, or a mix at 0.25.
    return f"{_layered_file_on_constant(s, NONE)}.outColor"


def layered_alpha_in(s):
    # MEASURE: outAlpha of In (2). Decides whether 0.4 is masked by the constant mix 0.25 or by the
    # file's alpha. A constant mask makes this plane uniform.
    return f"{_layered_file_on_constant(s, IN)}.outAlpha"


def layered_color_in(s):
    # MEASURE: outColor of In (2), same layers. Decides the colour mask (the constant mix, or the
    # file's alpha). The file colour is unused, so a mix mask makes this plane uniform.
    return f"{_layered_file_on_constant(s, IN)}.outColor"


def layered_alpha_out(s):
    # MEASURE: outAlpha of Out (3). Decides whether 0.4 is masked by 1 - 0.25 or by 1 - the file's
    # alpha. A constant mask makes this plane uniform.
    return f"{_layered_file_on_constant(s, OUT)}.outAlpha"


def layered_color_out(s):
    # MEASURE: outColor of Out (3), same layers. Decides the inverse mask (the constant mix, or the
    # file's alpha). A mix mask makes this plane uniform.
    return f"{_layered_file_on_constant(s, OUT)}.outColor"


def layered_alpha_difference(s):
    # MEASURE: outAlpha of Difference (7). Decides how the accumulated alpha 0.4 combines with the
    # file's alpha at mix 0.25.
    return f"{_layered_file_on_constant(s, DIFFERENCE)}.outAlpha"


def layered_color_difference(s):
    # MEASURE: outColor of Difference (7), same layers. Decides the colour operation and its mix.
    return f"{_layered_file_on_constant(s, DIFFERENCE)}.outColor"


def layered_alpha_lighten(s):
    # MEASURE: outAlpha of Lighten (8). Decides how the accumulated alpha 0.4 combines with the
    # file's alpha at mix 0.25.
    return f"{_layered_file_on_constant(s, LIGHTEN)}.outAlpha"


def layered_color_lighten(s):
    # MEASURE: outColor of Lighten (8), same layers. Decides the colour operation and its mix.
    return f"{_layered_file_on_constant(s, LIGHTEN)}.outColor"


def layered_alpha_darken(s):
    # MEASURE: outAlpha of Darken (9). Decides how the accumulated alpha 0.4 combines with the
    # file's alpha at mix 0.25.
    return f"{_layered_file_on_constant(s, DARKEN)}.outAlpha"


def layered_color_darken(s):
    # MEASURE: outColor of Darken (9), same layers. Decides the colour operation and its mix.
    return f"{_layered_file_on_constant(s, DARKEN)}.outColor"


def layered_alpha_saturate(s):
    # MEASURE: outAlpha of Saturate (10). Decides how the accumulated alpha 0.4 combines with the
    # file's alpha at mix 0.25.
    return f"{_layered_file_on_constant(s, SATURATE)}.outAlpha"


def layered_color_saturate(s):
    # MEASURE: outColor of Saturate (10), same layers. Decides the colour operation and its mix.
    return f"{_layered_file_on_constant(s, SATURATE)}.outColor"


def layered_alpha_desaturate(s):
    # MEASURE: outAlpha of Desaturate (11). Decides how the accumulated alpha 0.4 combines with the
    # file's alpha at mix 0.25.
    return f"{_layered_file_on_constant(s, DESATURATE)}.outAlpha"


def layered_color_desaturate(s):
    # MEASURE: outColor of Desaturate (11), same layers. Decides the colour operation and its mix.
    return f"{_layered_file_on_constant(s, DESATURATE)}.outColor"


def layered_alpha_illuminate(s):
    # MEASURE: outAlpha of Illuminate (12). Decides how the accumulated alpha 0.4 combines with the
    # file's alpha at mix 0.25.
    return f"{_layered_file_on_constant(s, ILLUMINATE)}.outAlpha"


def layered_color_illuminate(s):
    # MEASURE: outColor of Illuminate (12), same layers. Decides the colour operation and its mix.
    return f"{_layered_file_on_constant(s, ILLUMINATE)}.outColor"


def _layered_corrected_on_constant(s):
    # The file through a colorCorrect with alphaGain 0.6 (inAlpha connected), In over the 0.4 constant at mix 0.25.
    t = s.node("layeredTexture")
    c = s.node("colorCorrect", alphaGain=0.6)
    s.wire(f"{s.tex()}.outColor", f"{c}.inColor")
    s.wire(f"{s.tex()}.outAlpha", f"{c}.inAlpha")
    _layers(s, t, [(f"{c}.outColor", 0.25, IN), ((0.3, 0.55, 0.8), 0.4, OVER)])
    return t


def layered_alpha_corrected_in(s):
    # MEASURE: the layer colour comes from a colorCorrect, not a file. Decides which alpha In masks with:
    # the corrected alpha (0.6 x the file's), the file's own alpha, or 1 (a utility output without alpha).
    return f"{_layered_corrected_on_constant(s)}.outAlpha"


def layered_color_corrected_in(s):
    # MEASURE: outColor of the same stack (In masks the accumulated colour with that alpha).
    return f"{_layered_corrected_on_constant(s)}.outColor"


def ai_color_correct_luma_invert(s):
    # MEASURE: alphaIsLuminance and invertAlpha both on, outAlpha from the file colour. Decides whether
    # invert applies to that luminance, or only to the (unconnected, default) alpha.
    c = s.node("aiColorCorrect", alphaIsLuminance=True, invertAlpha=True)
    s.wire(f"{s.tex()}.outColor", f"{c}.input")
    return f"{c}.outAlpha"


def ai_color_correct_invert_alpha(s):
    # MEASURE: invertAlpha with alphaMultiply 0.5 and alphaAdd 0.25, driven by the file's radial outAlpha.
    # Decides whether invert and the multiply/add are both applied. These two numbers commute with invert
    # ((1 - a) * 0.5 + 0.25 == 1 - (a * 0.5 + 0.25)), so the plane shows that combined curve.
    c = s.node("aiColorCorrect", invertAlpha=True, alphaMultiply=0.5, alphaAdd=0.25)
    s.wire(f"{s.tex()}.outColor", f"{c}.input")
    alpha = next((name for name in ("inputA", "input_a")
                  if s.cmds.attributeQuery(name, node=c, exists=True)), None)
    assert alpha, "aiColorCorrect has no inputA or input_a for the file alpha"
    s.wire(f"{s.tex()}.outAlpha", f"{c}.{alpha}")
    return f"{c}.outAlpha"


def remap_hsv_range(s):
    # MEASURE: input 0.2..0.8 and output 0.1..0.9 on a coloured file, with identity hue, saturation and
    # value ramps (a batch remapHsv has none). Decides whether the range touches hue and saturation or only value.
    r = s.node("remapHsv", inputMin=0.2, inputMax=0.8, outputMin=0.1, outputMax=0.9)
    s.wire(f"{s.tex()}.outColor", f"{r}.color")
    for attr in ("hue", "saturation", "value"):
        s.ramp(r, attr, [(0.0, 0.0, LINEAR), (1.0, 1.0, LINEAR)])
    return f"{r}.outColor"


def remap_value_color_range(s):
    # MEASURE: the 3-entry colour ramp of remap_value_color, plus outputMin 0.2 and outputMax 0.7.
    # Decides whether that output range scales outColor or only outValue.
    r = s.node("remapValue", outputMin=0.2, outputMax=0.7)
    s.wire(f"{s.tex()}.outColorG", f"{r}.inputValue")
    s.ramp(r, "color", [(0.0, (1.0, 0.0, 0.0), LINEAR), (0.6, (0.0, 1.0, 0.0), SMOOTH), (1.0, (0.0, 0.2, 1.0), LINEAR)],
           kind="color")
    return f"{r}.outColor"


def color_correct_premultiply(s):
    # MEASURE: premultiplyResult with inAlpha from the file's radial outAlpha (not 1), and no other grade.
    # Decides whether outColor is scaled by that alpha.
    c = s.node("colorCorrect", premultiplyResult=True)
    s.wire(f"{s.tex()}.outColor", f"{c}.inColor")
    s.wire(f"{s.tex()}.outAlpha", f"{c}.inAlpha")
    return f"{c}.outColor"


def color_correct_unpremultiply(s):
    # MEASURE: unpremultiplyInput with the same non-1 file alpha. Decides whether outColor is divided by it.
    c = s.node("colorCorrect", unpremultiplyInput=True)
    s.wire(f"{s.tex()}.outColor", f"{c}.inColor")
    s.wire(f"{s.tex()}.outAlpha", f"{c}.inAlpha")
    return f"{c}.outColor"


def plain_file(s):
    return f"{s.tex()}.outColor"


CASES = (
    {"name": "layered_multiply_mask", "build": layered_multiply_mask},
    {"name": "layered_over_add", "build": layered_over_add},
    {"name": "layered_alpha", "build": layered_alpha, "scalar": True},
    {"name": "blend_colors", "build": blend_colors},
    {"name": "color_correct_hsv", "build": color_correct_hsv},
    {"name": "color_correct_gain_premultiply", "build": color_correct_gain_premultiply,
     "warn": "follows MtoA's export"},
    {"name": "remap_hsv", "build": remap_hsv},
    {"name": "multiply_divide_divide", "build": multiply_divide_divide},
    {"name": "multiply_divide_power", "build": multiply_divide_power},
    {"name": "plus_minus_average", "build": plus_minus_average},
    {"name": "condition_greater", "build": condition_greater},
    {"name": "set_range", "build": set_range},
    {"name": "remap_value_curve", "build": remap_value_curve, "scalar": True},
    {"name": "remap_value_spline_range", "build": remap_value_spline_range, "scalar": True},
    {"name": "remap_value_color", "build": remap_value_color},
    {"name": "remap_color", "build": remap_color},
    {"name": "reverse", "build": reverse},
    {"name": "clamp", "build": clamp},
    {"name": "gamma_correct", "build": gamma_correct},
    {"name": "luminance", "build": luminance, "scalar": True},
    {"name": "contrast", "build": contrast},
    {"name": "rgb_to_hsv", "build": rgb_to_hsv, "scalar": True},
    {"name": "hsv_to_rgb", "build": hsv_to_rgb},
    # Arnold's color_correct grades every texel; a 3x3 patch mean over the blue checker's edges is not the grade of
    # the mean (gamma 2), so the worst patch sits at 0.031 while the mean is 0.0012 (kick, 27 Nov 2026).
    {"name": "color_correct_saturate", "build": color_correct_saturate},
    {"name": "ai_color_correct", "build": ai_color_correct, "max_atol": 0.04},
    {"name": "ai_layer_rgba", "build": ai_layer_rgba},
    {"name": "ai_range", "build": ai_range},
    {"name": "ai_multiply_add", "build": ai_multiply_add},
    {"name": "ai_subtract_divide", "build": ai_subtract_divide},
    {"name": "ai_clamp", "build": ai_clamp},
    {"name": "file_gain_texture", "build": file_gain_texture},
    {"name": "lookdev_combined", "build": lookdev_combined},
    {"name": "ai_layer_rgba_defaults", "build": ai_layer_rgba_defaults},
    {"name": "ai_layer_rgba_minus", "build": ai_layer_rgba_minus},
    {"name": "ai_layer_rgba_divide", "build": ai_layer_rgba_divide},
    # Constant layer alphas: Arnold's outAlpha may be uniform. The level is the measurement.
    {"name": "layered_alpha_multiply", "build": layered_alpha_multiply, "scalar": True, "flat": True},
    {"name": "layered_alpha_add", "build": layered_alpha_add, "scalar": True, "flat": True},
    {"name": "layered_subtract", "build": layered_subtract},
    # In and Out scale the constant accumulation and can ignore the file, so those planes may be uniform.
    {"name": "layered_alpha_none", "build": layered_alpha_none, "scalar": True},
    {"name": "layered_color_none", "build": layered_color_none},
    {"name": "layered_alpha_in", "build": layered_alpha_in, "scalar": True, "flat": True},
    {"name": "layered_color_in", "build": layered_color_in, "flat": True},
    {"name": "layered_alpha_out", "build": layered_alpha_out, "scalar": True, "flat": True},
    {"name": "layered_color_out", "build": layered_color_out, "flat": True},
    {"name": "layered_alpha_difference", "build": layered_alpha_difference, "scalar": True},
    {"name": "layered_color_difference", "build": layered_color_difference},
    {"name": "layered_alpha_lighten", "build": layered_alpha_lighten, "scalar": True},
    {"name": "layered_color_lighten", "build": layered_color_lighten},
    {"name": "layered_alpha_darken", "build": layered_alpha_darken, "scalar": True},
    {"name": "layered_color_darken", "build": layered_color_darken},
    {"name": "layered_alpha_saturate", "build": layered_alpha_saturate, "scalar": True},
    {"name": "layered_color_saturate", "build": layered_color_saturate},
    {"name": "layered_alpha_desaturate", "build": layered_alpha_desaturate, "scalar": True, "flat": True},
    {"name": "layered_color_desaturate", "build": layered_color_desaturate},
    {"name": "layered_alpha_illuminate", "build": layered_alpha_illuminate, "scalar": True},
    {"name": "layered_color_illuminate", "build": layered_color_illuminate},
    {"name": "layered_alpha_corrected_in", "build": layered_alpha_corrected_in, "scalar": True, "flat": True},
    {"name": "layered_color_corrected_in", "build": layered_color_corrected_in, "flat": True},
    {"name": "ai_color_correct_luma_invert", "build": ai_color_correct_luma_invert, "scalar": True},
    {"name": "ai_color_correct_invert_alpha", "build": ai_color_correct_invert_alpha, "scalar": True},
    {"name": "remap_hsv_range", "build": remap_hsv_range},
    {"name": "remap_value_color_range", "build": remap_value_color_range},
    # MtoA's premultiplyResult divides and unpremultiplyInput multiplies. Each warns once.
    {"name": "color_correct_premultiply", "build": color_correct_premultiply,
     "warn": "follows MtoA's export"},
    {"name": "color_correct_unpremultiply", "build": color_correct_unpremultiply,
     "warn": "follows MtoA's export"},
    {"name": "plain_file", "build": plain_file},
)


def _check_layout():
    assert len(CASES) <= COLS * ROWS, (len(CASES), COLS, ROWS)
    assert len({case["name"] for case in CASES}) == len(CASES)
    assert WIDTH == COLS * PLANE_PX + (COLS - 1) * GAP_PX, (WIDTH, PLANE_PX, GAP_PX)
    assert HEIGHT == ROWS * PLANE_PX + (ROWS - 1) * GAP_PX, (HEIGHT, PLANE_PX, GAP_PX)
    base._check_layout()


def build_scene(cmds, textures):
    import mtoa.core

    cmds.file(new=True, force=True)
    cmds.loadPlugin("lookdevKit", quiet=True)  # colorCorrect
    cmds.upAxis(axis="y")
    cmds.currentUnit(linear="cm")
    cmds.colorManagementPrefs(edit=True, renderingSpaceName=arnold_reference.REFERENCE_RENDERING_SPACE)
    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.lightLinking", 1)
    cmds.setAttr("defaultArnoldRenderOptions.shadowLinking", 2)

    cam, cam_shape = cmds.camera(name="Top", orthographic=True, orthographicWidth=GRID_W)
    cam, cam_shape = cmds.ls(cam, long=True)[0], cmds.ls(cam_shape, long=True)[0]
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.setAttr(f"{cam}.translateY", 10)
    cmds.setAttr(f"{cam}.rotateX", -90)

    light = cmds.directionalLight(name="Down", intensity=1)
    transform = cmds.listRelatives(light, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{transform}.rotateX", -90)
    light = cmds.ls(light, long=True)[0]
    cmds.setAttr(f"{light}.color", 1, 1, 1, type="double3")
    cmds.setAttr(f"{light}.aiAngle", 0)
    cmds.setAttr(f"{light}.aiCastShadows", False)

    planes = []
    for index, case in enumerate(CASES):
        col, row = index % COLS, index // COLS
        name = case["name"]
        plane = cmds.polyPlane(name=name, width=PLANE, height=PLANE, subdivisionsX=1, subdivisionsY=1,
                               constructionHistory=False)[0]
        cmds.move(-GRID_W / 2 + PLANE / 2 + col * (PLANE + GAP), 0, -GRID_H / 2 + PLANE / 2 + row * (PLANE + GAP), plane)
        shader = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{name}Mat")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
        cmds.setAttr(f"{shader}.specularWeight", 0)
        cmds.setAttr(f"{shader}.coatWeight", 0)
        cmds.setAttr(f"{shader}.baseDiffuseRoughness", 0)
        cmds.sets(plane, edit=True, forceElement=group)
        plug = case["build"](Scene(cmds, textures, name))
        if case.get("scalar"):
            cmds.connectAttr(plug, f"{shader}.geometryOpacity", force=True)
            cmds.setAttr(f"{shader}.baseColor", 1, 1, 1, type="double3")
        else:
            cmds.setAttr(f"{shader}.baseWeight", 1)
            cmds.connectAttr(plug, f"{shader}.baseColor", force=True)
        planes.append({"name": name, "shader": shader, "sg": group, "col": col, "row": row})
    cmds.select(clear=True)
    return cam_shape, planes


def measure(oiiotool, exr) -> dict[str, list]:
    rgb = read(oiiotool, exr, "R,G,B")
    assert rgb.shape == (HEIGHT, WIDTH, 3), (exr, rgb.shape)
    grids = {}
    for index, case in enumerate(CASES):
        x0, y0 = base._origin(index % COLS, index // COLS)
        grid = [[[float(c) for c in rgb[y:y + PATCH, x:x + PATCH].mean(axis=(0, 1))] for x in base._stops(x0)]
                for y in base._stops(y0)]
        assert np.isfinite(grid).all(), case["name"]
        grids[case["name"]] = grid
    return grids


def check_metrics(actual, reference):
    failures = []
    for case in CASES:
        name = case["name"]
        got = np.asarray(actual[name], dtype=np.float64)
        expected = np.asarray(reference[name], dtype=np.float64)
        assert got.shape == expected.shape == (PATCHES, PATCHES, 3), (name, got.shape, expected.shape)
        diff = np.abs(got - expected)
        mean, maximum = float(diff.mean()), float(diff.max())
        print(f"{name}: mean abs {mean:.5f} max abs {maximum:.5f}")
        max_tol = case.get("max_atol", MAX_ATOL)
        if mean > MEAN_ATOL or maximum > max_tol:
            failures.append(f"{name} mean {mean:.5f} (tol {MEAN_ATOL}) max {maximum:.5f} (tol {max_tol})")
        for label, grid in (("Cycles", got), ("Arnold", expected)):
            spread = float(grid.std())
            if spread < MIN_SPREAD and not case.get("flat"):
                failures.append(f"{name} {label} is flat (std {spread:.5f})")
    if failures:
        raise AssertionError("utility texture networks differ from Arnold: " + "; ".join(failures))


def _warning_problems(messages, allowed):
    """Messages that fail the no-warning rule.

    A case with allowed text must carry exactly one warning containing it, and no other warning.
    """
    if not allowed:
        return list(messages)
    matches = [message for message in messages if allowed in message]
    others = [message for message in messages if allowed not in message]
    if len(matches) == 1 and not others:
        return []
    return list(messages) or [f"expected exactly one warning containing {allowed!r}"]


def material_warnings(cmds, planes):
    import cycles_materials

    allowed = {case["name"]: case["warn"] for case in CASES if case.get("warn")}
    found = {}
    for plane in planes:
        name = plane["name"]
        material = cycles_materials.read_material(cmds, plane["shader"])
        if material is None:
            found[name] = ["read_material returned nothing"]
            continue
        messages = list(material.warnings)
        for message in messages:
            print(f"WARNING {name}: {message}")
        unexpected = _warning_problems(messages, allowed.get(name))
        if unexpected:
            found[name] = unexpected
        elif "base_color" not in material.textures and "alpha" not in material.textures:
            found[name] = ["no texture reached the shader"]
    return found


def verify(cmds, root, args):
    import cycles_render
    import silica_maya

    _check_layout()
    oiiotool = args.oiiotool or silica_maya._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    install = cycles_render.require_install()
    refresh = arnold_reference.refresh_requested()
    reference = {} if refresh else arnold_reference.load(REFERENCE, required_cases=tuple(c["name"] for c in CASES))
    textures = base.write_textures(root)
    textures["alt"] = textures["udim"].with_name("tex.1002.png")
    camera_shape, planes = build_scene(cmds, textures)
    warned = material_warnings(cmds, planes)
    stage = root / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=camera_shape, width=WIDTH, height=HEIGHT, spp=SPP)
    base.check_viewport_parity(cmds, stage, planes)

    if refresh:
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, camera_shape, root, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
            light_links=cmds.getAttr("defaultArnoldRenderOptions.lightLinking"),
            shadow_links=cmds.getAttr("defaultArnoldRenderOptions.shadowLinking"))
        reference = measure(oiiotool, arnold_exr)
        flat_ok = {case["name"] for case in CASES if case.get("flat")}
        flat = [name for name, grid in reference.items()
                if float(np.asarray(grid).std()) < MIN_SPREAD and name not in flat_ok]
        if flat:
            raise AssertionError(f"Arnold planes are flat, not stored: {flat}")
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, reference, {**meta, "width": WIDTH, "height": HEIGHT, "aa": ARNOLD_AA,
                                                     "spp": SPP, "patches": PATCHES, "patch_pixels": PATCH})

    exr = root / f"cycles-{args.device.lower()}.exr"
    command = [str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device", args.device,
               "--width", str(WIDTH), "--height", str(HEIGHT), "--samples", str(SPP),
               "--max-bounces", "0", "--diffuse-bounces", "0", "--glossy-bounces", "0",
               "--transmission-bounces", "0", "--adaptive-threshold", "0",
               "--output", f"beauty={exr}"]
    with exr.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    check_metrics(measure(oiiotool, exr), reference)
    print(f"PASS utility texture patch colours vs Arnold ({args.device}, {len(CASES)} planes)")
    # material_warnings already accepts exactly one warning containing the case "warn" text.
    if warned:
        raise AssertionError(f"materials reported Cycles warnings: {sorted(warned)}")
    print(f"PASS utility networks translate natively without warnings ({len(planes)} materials)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-texture-utility-") as scratch:
        root = (args.keep or Path(scratch)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(scratch) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            verify(cmds, root, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
