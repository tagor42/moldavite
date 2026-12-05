"""Maya hair sources and aiStandardHair translation for Moldavite (Cycles / hdCycles).

Hair sources exported to USD BasisCurves (matching MtoA's rendering rules):

1. Plain Maya ``nurbsCurve``:
   - MtoA renders a ``nurbsCurve`` only when ``aiRenderCurve`` is True, using constant diameter
     ``aiCurveWidth`` (default 0.01), sampling along its cubic B-spline/NURBS spans
     (``aiSampleRate``), ribbon mode by default (``aiMode == 0``), and shading from
     ``aiCurveShader`` when ``aiOverrideShader`` is True or the assigned shading group.
   - To keep existing Moldavite scenes unchanged (``golden_scenes.py``, ``verify_cycles_curve_shape``),
     standalone ``nurbsCurve`` shapes without ``aiRenderCurve`` keep Moldavite's default curve radii
     (``maya_scene.curve_radii_at``). Follicle guide curves (``startPosition`` / ``restPosition``)
     never render unless ``aiRenderCurve`` is True; follicle output curves (``outCurve``) render
     only when ``aiRenderCurve`` is True or when their ``hairSystem`` has no visible ``pfxHair``.

2. XGen interactive grooms (``xgmSplineDescription``):
   - MtoA exports the evaluated render splines from ``xgmSplineDescription`` (after all modifiers,
     with per-CV width from ``xgmSplineBase.width`` / ``widthRamp`` / ``taper`` / ``widthScale``,
     cubic B-spline basis with clamped/phantom endpoints, ribbon mode by default, uniform root UV
     from the bound scalp mesh, and any per-strand colour such as ``groom_color`` / ``color``).
     Guide shapes (``xgmSplineGuide``) are not rendered.
   - Moldavite exports via XGen's own ``cmds.xgmSplineCache(export=True, ...)`` into a temporary
     Ogawa Alembic file and reads it through MayaUSD's ``Usd.Stage.Open`` (``usdAbc``), with a
     pure-Python Ogawa ``ICurves`` fallback if ``usdAbc`` is unavailable. Cubic B-spline CVs are
     evaluated into linear keys so Cycles' interpolating curve keys lie on the B-spline curve.

3. nHair (``hairSystem`` / ``pfxHair`` / output curves):
   - When a visible ``pfxHair`` shape is connected to ``hairSystem.outputRenderHairs``, MtoA reads
     the evaluated render hairs through ``MFnPfxGeometry::getLineData`` (honouring
     ``hairsPerClump``, ``subSegments``, ``thinning``, ``clumpWidth``, ``hairWidth``,
     ``hairWidthScale``, ``hairColor``, ``hairColorScale`` and per-strand randomization), uses
     ``MRenderLine::getWidth()`` as strand radius, computes root UVs on the scalp mesh, passes
     per-vertex colour, and binds ``hairSystem.aiHairShader`` (when ``aiOverrideHair`` is True) or
     the shading group on ``pfxHair`` / ``hairSystem``.
   - When no visible ``pfxHair`` exists, visible ``follicle.outCurve`` ``nurbsCurve`` shapes
     render with ``aiCurveWidth`` (if ``aiRenderCurve`` is True) or ``hairSystem.hairWidth`` *
     ``hairWidthScale``, root UV ``(follicle.parameterU, follicle.parameterV)``, and ``hairColor``.

Shader translation (``aiStandardHair`` -> Cycles ``principled_hair_bsdf``):
   - Arnold's ``standard_hair`` implements Chiang et al. (2016), matching Cycles' ``Chiang``
     Principled Hair BSDF model (``Melanin concentration`` parametrization, where ``tint`` adds
     dye absorption ``sigma_from_reflectance(base * baseColor, radial_roughness)`` on top of
     ``sigma_from_concentration(eumelanin, pheomelanin)``). Set ``SILICA_HAIR_MODEL=Huang`` to
     measure Cycles' ``Huang`` model against ``kick``.
"""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

Point = tuple[float, float, float]
Color = tuple[float, float, float]
UV = tuple[float, float]

DEFAULT_HAIR_MODEL = "Chiang"
VALID_HAIR_MODELS = ("Chiang", "Huang")
_HAIR_MODEL_ENV = "SILICA_HAIR_MODEL"

# MtoA aiStandardHair attribute defaults.
STANDARD_HAIR_DEFAULTS: dict[str, float | bool | int | Color] = {
    "base": 1.0,
    "baseColor": (1.0, 1.0, 1.0),
    "melanin": 1.0,
    "melaninRedness": 0.5,
    "melaninRandomize": 0.0,
    "roughness": 0.2,
    "roughnessAnisotropic": False,
    "azimuthalRoughness": 0.2,
    "ior": 1.55,
    "shift": 3.0,
    "specular": 1.0,
    "specularTint": (1.0, 1.0, 1.0),
    "specular2": 1.0,
    "specular2Tint": (1.0, 1.0, 1.0),
    "transmission": 1.0,
    "transmissionTint": (1.0, 1.0, 1.0),
    "diffuse": 0.0,
    "diffuseColor": (1.0, 1.0, 1.0),
    "emission": 0.0,
    "emissionColor": (1.0, 1.0, 1.0),
    "opacity": (1.0, 1.0, 1.0),
    "indirectDiffuse": 1.0,
    "indirectSpecular": 1.0,
    "extraDepth": 16,
    "extraSamples": 0,
}

# Linkable aiStandardHair attributes -> internal Cycles hair material sockets.
STANDARD_HAIR_TEXTURED: dict[str, str] = {
    "baseColor": "tint",
    "melanin": "melanin",
    "melaninRedness": "melanin_redness",
    "melaninRandomize": "random_color",
    "roughness": "roughness",
    "azimuthalRoughness": "radial_roughness",
    "ior": "ior",
    "shift": "offset",
    "specular": "R",
    "transmission": "TT",
    "specular2": "TRT",
    "diffuse": "diffuse_weight",
    "diffuseColor": "diffuse_color",
    "emission": "emission_strength",
    "emissionColor": "emission_color",
    "opacity": "alpha",
}

STANDARD_HAIR_COLOR_SOCKETS = frozenset(("tint", "diffuse_color", "emission_color"))
STANDARD_HAIR_CONSTANTS = frozenset((
    "base", "roughnessAnisotropic", "indirectDiffuse", "indirectSpecular", "extraDepth", "extraSamples",
))
STANDARD_HAIR_LOBE_WEIGHTS = ("specular", "specular2", "transmission")
STANDARD_HAIR_LOBE_TINTS = ("specularTint", "specular2Tint", "transmissionTint")

# Sockets written directly onto cycles:principled_hair_bsdf (others are closure wrappers or flags).
PRINCIPLED_HAIR_SOCKETS = frozenset((
    "model", "parametrization", "melanin", "melanin_redness", "random_color", "tint",
    "roughness", "radial_roughness", "ior", "offset", "coat", "aspect_ratio", "R", "TT", "TRT",
))

_TINT_FLOOR = 1e-10
_DEFAULT_MTOA_CURVE_WIDTH = 0.01
_DEFAULT_BSPLINE_SAMPLES = 4

# Melanin absorption. Arnold standard_hair and Cycles Principled Hair both build the RGB absorption
# coefficient sigma of the hair fibre from two pigment vectors, but their numbers differ:
#   - Cycles: sigma = c * pigment, c = -ln(1 - melanin), pigment vectors normalised to mean 1.0
#     (cycles-src/src/kernel/closure/bsdf_util.h:bsdf_principled_hair_sigma_from_concentration), used
#     as-is in the working RGB space.
#   - Arnold: quadratic concentration in melanin (sigma ~ m^2, measured below) and pigment colours that
#     are not the Cycles numbers once expressed in the ACEScg rendering space.
# Arnold's sigma was MEASURED against licensed kick (2026-11-30, ACEScg, isolated strands under a uniform
# dome, so only the fibre absorption changes): the total strand flux of each colour channel is a
# monotone function of sigma, which the Cycles Principled Hair with a direct absorption coefficient
# gives on a sigma grid; inverting Arnold's per-channel flux through that curve gives Arnold's sigma in
# Cycles units. Results for melanin 0.1..0.5: sigma follows m^2 within 3 %, and is linear in
# melaninRedness (5 steps), with sigma/m^2 = EU at redness 0 and PH at redness 1. The shape matches
# 4.3 * (linear sRGB -> ACEScg matrix) * (mean-1 d'Eon pigment vectors), i.e. Arnold's pigment colours
# are authored in sRGB and carried into the rendering space. A d'Eon-based 1:1 sigma match (as before)
# is 1.5-2x too absorbing in G and B and overshoots by about 10 % in R.
ARNOLD_EUMELANIN_SIGMA_PER_M2: Color = (2.888, 3.638, 6.635)
ARNOLD_PHEOMELANIN_SIGMA_PER_M2: Color = (2.258, 3.156, 7.366)
CYCLES_EUMELANIN_SIGMA: Color = (0.506, 0.841, 1.653)
CYCLES_PHEOMELANIN_SIGMA: Color = (0.343, 0.733, 1.924)
# Cycles concentration per unit m^2 so that c * CYCLES_EUMELANIN_SIGMA best fits Arnold's sigma. A
# non-negative least-squares fit of each Arnold pigment on the two Cycles pigments (relative error
# per channel, weights R:G:B = 0.27:0.67:0.05 = luminance) puts all weight on the Cycles eumelanin
# vector (Cycles' pheomelanin vector is steeper in blue than Arnold's), so Cycles' melanin_redness is
# always 0. Fit errors per channel (R, G, B): eumelanin -22 %, +3 %, +11 %; pheomelanin -14 %, +2 %,
# -14 %. Against kick, the total strand flux of isolated strands then agrees within +/-3 %
# (luminance) over melanin 0.2..1.0 and redness 0..1.
MELANIN_EU_K = 4.441
MELANIN_PHEO_K = 3.828


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def _rgb(value) -> Color:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    scalar = float(value)
    return (scalar, scalar, scalar)


def arnold_melanin_sigma(melanin: float, melanin_redness: float) -> Color:
    """Arnold standard_hair RGB absorption coefficient sigma from (melanin, melaninRedness), in Cycles
    sigma units (measured against kick, see the constants above)."""
    m = _clamp(float(melanin), 0.0, 1.0)
    r = _clamp(float(melanin_redness), 0.0, 1.0)
    return tuple(
        m * m * (ae * (1.0 - r) + ap * r)
        for ae, ap in zip(ARNOLD_EUMELANIN_SIGMA_PER_M2, ARNOLD_PHEOMELANIN_SIGMA_PER_M2)
    )


def cycles_melanin_sigma(melanin: float, melanin_redness: float) -> Color:
    """Cycles Principled Hair RGB absorption coefficient sigma from Cycles' (melanin, melanin_redness)."""
    m = _clamp(float(melanin), 0.0, 1.0)
    r = _clamp(float(melanin_redness), 0.0, 1.0)
    conc = -math.log(max(1.0 - m, 1e-4))
    eu = conc * (1.0 - r)
    pheo = conc * r
    return tuple(
        eu * ce + pheo * cp
        for ce, cp in zip(CYCLES_EUMELANIN_SIGMA, CYCLES_PHEOMELANIN_SIGMA)
    )


def melanin_effective_k(melanin_redness: float) -> float:
    """Cycles concentration per unit melanin^2 for an Arnold melaninRedness (linear in redness, as Arnold's sigma is)."""
    r = _clamp(float(melanin_redness), 0.0, 1.0)
    return MELANIN_EU_K * (1.0 - r) + MELANIN_PHEO_K * r


def standard_hair_melanin_to_cycles(melanin: float, melanin_redness: float) -> tuple[float, float]:
    """Map Arnold standard_hair (melanin, melaninRedness) in [0, 1] to Cycles Principled Hair
    (melanin, melanin_redness) with a similar RGB absorption coefficient.

    Arnold's concentration is quadratic in melanin; Cycles maps melanin m_c to the concentration
    c = -ln(1 - m_c). The Cycles concentration c = m^2 * k(redness) is inverted, m_c = 1 - exp(-c).
    The redness stays 0 (eumelanin only): see MELANIN_EU_K for the fit of Arnold's sigma.
    """
    m = _clamp(float(melanin), 0.0, 1.0)
    c_cycles = m * m * melanin_effective_k(melanin_redness)
    return _clamp(1.0 - math.exp(-c_cycles), 0.0, 1.0), 0.0


def standard_hair_tint_to_cycles(base: float, base_color: Color) -> Color:
    """Map Arnold standard_hair (base, baseColor) to Cycles Principled Hair tint.

    Clamped to [_TINT_FLOOR, 1.0]: values <= 0 would yield -inf in log(tint), while values > 1
    would yield positive log(tint)^2 and erroneously add absorption in Cycles.
    """
    bw = max(0.0, float(base))
    return tuple(_clamp(float(c) * bw, _TINT_FLOOR, 1.0) for c in _rgb(base_color))


def hair_model(override: str | None = None) -> str:
    """Cycles Principled Hair BSDF model ('Chiang' or 'Huang')."""
    raw = override if override is not None else os.environ.get(_HAIR_MODEL_ENV, "")
    if raw:
        key = raw.strip().lower()
        if key == "chiang":
            return "Chiang"
        if key == "huang":
            return "Huang"
        raise ValueError(f"Unsupported Cycles hair model {raw!r}; expected one of {VALID_HAIR_MODELS}")
    return DEFAULT_HAIR_MODEL


def standard_hair_to_cycles(get, *, model: str | None = None) -> tuple[dict, list[str]]:
    """Map aiStandardHair attribute values (get(attr) -> float/bool/3-tuple) to Cycles
    principled_hair_bsdf parameters plus optional diffuse/emission/opacity wrapper parameters.

    Returns ``(params, warnings)``. ``params`` always uses Cycles' ``Melanin concentration``
    parametrization: when ``melanin == 0`` its melanin absorption is zero and ``tint = base * baseColor``
    gives the exact Chiang reflectance-to-absorption dye curve; when ``melanin > 0`` both absorption
    coefficients add, matching Arnold's ``standard_hair``.
    """
    chosen = hair_model(model)
    warnings: list[str] = []

    def read(attr: str):
        try:
            value = get(attr)
        except Exception:
            return STANDARD_HAIR_DEFAULTS[attr]
        return STANDARD_HAIR_DEFAULTS[attr] if value is None else value

    base = max(0.0, float(read("base")))
    base_color = _rgb(read("baseColor"))
    tint = standard_hair_tint_to_cycles(base, base_color)

    melanin_raw = _clamp(float(read("melanin")), 0.0, 1.0)
    melanin_redness_raw = _clamp(float(read("melaninRedness")), 0.0, 1.0)
    melanin, melanin_redness = standard_hair_melanin_to_cycles(melanin_raw, melanin_redness_raw)
    melanin_randomize = _clamp(float(read("melaninRandomize")), 0.0, 1.0)

    roughness = _clamp(float(read("roughness")), 0.0, 1.0)
    aniso = bool(read("roughnessAnisotropic"))
    azimuthal = _clamp(float(read("azimuthalRoughness")), 0.0, 1.0) if aniso else roughness
    ior = max(1.0, float(read("ior")))
    shift_deg = float(read("shift"))

    specular = max(0.0, float(read("specular")))
    specular2 = max(0.0, float(read("specular2")))
    transmission = max(0.0, float(read("transmission")))

    diffuse = _clamp(float(read("diffuse")), 0.0, 1.0)
    diffuse_color = tuple(max(0.0, c) for c in _rgb(read("diffuseColor")))
    emission = max(0.0, float(read("emission")))
    emission_color = tuple(max(0.0, c) for c in _rgb(read("emissionColor")))
    opacity = _rgb(read("opacity"))
    alpha = _clamp((opacity[0] + opacity[1] + opacity[2]) / 3.0, 0.0, 1.0)
    if max(opacity) - min(opacity) > 1e-4:
        warnings.append(
            f"aiStandardHair opacity={opacity}: Cycles hair opacity mix uses scalar mean alpha={alpha:.4g}"
        )

    if chosen == "Chiang":
        changed_lobes = [name for name, val in (("specular", specular), ("specular2", specular2),
                                                ("transmission", transmission))
                         if abs(val - 1.0) > 1e-4]
        if changed_lobes:
            warnings.append(
                f"aiStandardHair {', '.join(changed_lobes)} != 1.0: Cycles' Chiang Principled Hair BSDF "
                "does not scale individual R/TT/TRT lobe weights (supported only in Huang)"
            )
    elif aniso and abs(azimuthal - roughness) > 1e-4:
        warnings.append(
            "aiStandardHair roughnessAnisotropic / azimuthalRoughness: Cycles' Huang Principled Hair BSDF "
            "uses longitudinal roughness for both directions and ignores radial_roughness"
        )

    for attr in STANDARD_HAIR_LOBE_TINTS:
        color = _rgb(read(attr))
        if any(abs(c - 1.0) > 1e-4 for c in color):
            warnings.append(
                f"aiStandardHair {attr}={color}: Cycles' Principled Hair BSDF has no per-lobe tint colour"
            )

    for attr, default in (("indirectDiffuse", 1.0), ("indirectSpecular", 1.0)):
        val = float(read(attr))
        if abs(val - default) > 1e-4:
            warnings.append(
                f"aiStandardHair {attr}={val:g}: Cycles has no per-shader indirect hair multiplier"
            )
    extra_depth = int(round(float(read("extraDepth"))))
    if extra_depth != 16:
        warnings.append(
            f"aiStandardHair extraDepth={extra_depth}: Cycles uses global bounce limits (no per-shader extra hair depth)"
        )
    extra_samples = int(round(float(read("extraSamples"))))
    if extra_samples != 0:
        warnings.append(
            f"aiStandardHair extraSamples={extra_samples}: Cycles has no per-shader extra hair samples"
        )

    params = {
        "model": chosen,
        "parametrization": "Melanin concentration",
        "melanin": melanin,
        "melanin_redness": melanin_redness,
        "random_color": melanin_randomize,
        "tint": tint,
        "roughness": roughness,
        "radial_roughness": azimuthal,
        "ior": ior,
        # Arnold's positive shift tilts the cuticle scales the opposite way to Cycles' positive offset:
        # the R/TT/TRT lobes shift to the other side of the specular cone (measured against kick with
        # a distant light swept along a strand: with offset = -shift the longitudinal profiles agree
        # to within 1 % over -40..+40 deg; with offset = +shift the lobe sits mirrored).
        "offset": -math.radians(shift_deg),
        "coat": 0.0,
        "diffuse_weight": diffuse,
        "diffuse_color": diffuse_color,
        "emission_strength": emission,
        "emission_color": emission_color,
        "alpha": alpha,
        "_base_weight": base,
        "_roughness_anisotropic": aniso,
        "_melanin_raw": melanin_raw,
        "_melanin_redness_raw": melanin_redness_raw,
    }
    if chosen == "Huang":
        params["aspect_ratio"] = 1.0
        params["R"] = specular
        params["TT"] = transmission
        params["TRT"] = specular2
    return params, warnings


# ---------------------------------------------------------------------------
# Pure-Python hair geometry & curve evaluation helpers
# ---------------------------------------------------------------------------


@dataclass
class HairData:
    """Multi-strand linear BasisCurves payload for Cycles (hdCycles)."""
    counts: list[int]
    points: list[Point]
    widths: list[float]
    root_uvs: list[UV] | None = None
    colors: list[Color] | None = None
    color_interpolation: str = "uniform"  # "uniform" (per strand) or "vertex" (per key)
    curve_type: str = "linear"
    wrap: str = "nonperiodic"
    source_kind: str = ""


def _bspline_weights(u: float) -> tuple[float, float, float, float]:
    m = 1.0 - u
    u2 = u * u
    u3 = u2 * u
    return (
        (m * m * m) / 6.0,
        (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
        (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
        u3 / 6.0,
    )


def _catmull_rom_weights(u: float) -> tuple[float, float, float, float]:
    u2 = u * u
    u3 = u2 * u
    return (
        0.5 * (-u3 + 2.0 * u2 - u),
        0.5 * (3.0 * u3 - 5.0 * u2 + 2.0),
        0.5 * (-3.0 * u3 + 4.0 * u2 + u),
        0.5 * (u3 - u2),
    )


def _bezier_weights(u: float) -> tuple[float, float, float, float]:
    m = 1.0 - u
    return (m * m * m, 3.0 * m * m * u, 3.0 * m * u * u, u * u * u)


def _eval_cubic_strand(
    points: Sequence[Point],
    widths: Sequence[float],
    weight_fn,
    *,
    step: int = 1,
    widths_interpolation: str = "vertex",
    samples_per_span: int = _DEFAULT_BSPLINE_SAMPLES,
) -> tuple[list[Point], list[float]]:
    n = len(points)
    if n < 4 or samples_per_span < 1:
        if n < 2:
            return [], []
        w_out = _expand_linear_widths(n, widths, widths_interpolation)
        return [(float(p[0]), float(p[1]), float(p[2])) for p in points], w_out

    spans = list(range(0, n - 3, step))
    if not spans:
        return [], []
    num_spans = len(spans)
    out_pts: list[Point] = []
    out_w: list[float] = []
    for s_idx, i in enumerate(spans):
        p0, p1, p2, p3 = points[i], points[i + 1], points[i + 2], points[i + 3]
        last = s_idx == num_spans - 1
        count = samples_per_span + (1 if last else 0)
        for j in range(count):
            u = j / samples_per_span
            b0, b1, b2, b3 = weight_fn(u)
            out_pts.append((
                b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
            ))
            if widths_interpolation == "vertex" and len(widths) >= i + 4:
                w = b0 * widths[i] + b1 * widths[i + 1] + b2 * widths[i + 2] + b3 * widths[i + 3]
            elif widths_interpolation == "varying" and len(widths) >= s_idx + 2:
                w = (1.0 - u) * widths[s_idx] + u * widths[s_idx + 1]
            elif widths:
                w = widths[0]
            else:
                w = _DEFAULT_MTOA_CURVE_WIDTH
            out_w.append(max(0.0, float(w)))
    return out_pts, out_w


def _expand_linear_widths(n: int, widths: Sequence[float], interpolation: str) -> list[float]:
    if not widths:
        return [_DEFAULT_MTOA_CURVE_WIDTH] * n
    if interpolation in ("vertex", "varying") and len(widths) == n:
        return [max(0.0, float(w)) for w in widths]
    return [max(0.0, float(widths[0]))] * n


def eval_cubic_bspline_strand(
    points: Sequence[Point],
    widths: Sequence[float],
    *,
    widths_interpolation: str = "vertex",
    samples_per_span: int = _DEFAULT_BSPLINE_SAMPLES,
    pinned: bool = False,
) -> tuple[list[Point], list[float]]:
    """Sample a USD/Alembic uniform cubic B-spline strand into linear keys lying on the curve.

    With ``pinned=True`` (USD ``wrap=pinned``), repeats the first and last CV twice so the curve
    interpolates its root and tip endpoints.
    """
    if pinned and len(points) >= 2:
        points = [points[0], points[0], *points, points[-1], points[-1]]
        if widths_interpolation == "vertex" and len(widths) == len(points) - 4:
            widths = [widths[0], widths[0], *widths, widths[-1], widths[-1]]
    return _eval_cubic_strand(
        points, widths, _bspline_weights, step=1,
        widths_interpolation=widths_interpolation, samples_per_span=samples_per_span,
    )


def eval_cubic_catmull_rom_strand(
    points: Sequence[Point],
    widths: Sequence[float],
    *,
    widths_interpolation: str = "vertex",
    samples_per_span: int = _DEFAULT_BSPLINE_SAMPLES,
) -> tuple[list[Point], list[float]]:
    """Sample a USD/Alembic Catmull-Rom cubic strand into linear keys lying on the curve."""
    return _eval_cubic_strand(
        points, widths, _catmull_rom_weights, step=1,
        widths_interpolation=widths_interpolation, samples_per_span=samples_per_span,
    )


def eval_cubic_bezier_strand(
    points: Sequence[Point],
    widths: Sequence[float],
    *,
    widths_interpolation: str = "vertex",
    samples_per_span: int = _DEFAULT_BSPLINE_SAMPLES,
) -> tuple[list[Point], list[float]]:
    """Sample a USD cubic Bezier strand (3k+1 control points) into linear keys lying on the curve."""
    return _eval_cubic_strand(
        points, widths, _bezier_weights, step=3,
        widths_interpolation=widths_interpolation, samples_per_span=samples_per_span,
    )


def sample_basis_curves(
    counts: Sequence[int],
    points: Sequence[Point],
    widths: Sequence[float],
    *,
    curve_type: str = "linear",
    basis: str = "bspline",
    wrap: str = "nonperiodic",
    widths_interpolation: str = "vertex",
    samples_per_span: int = _DEFAULT_BSPLINE_SAMPLES,
    root_uvs: Sequence[UV] | None = None,
    colors: Sequence[Color] | None = None,
    color_interpolation: str = "uniform",
    width_scale: float = 1.0,
    source_kind: str = "",
) -> HairData:
    """Convert any USD BasisCurves topology (linear or cubic bspline/catmullRom/bezier) into
    linear BasisCurves keys with vertex widths for hdCycles.

    Preserves uniform root UVs and uniform/vertex colours, dropping degenerate strands (< 2 keys).
    """
    is_cubic = str(curve_type).lower() == "cubic"
    basis_key = str(basis).lower()
    if basis_key == "catmullrom":
        weight_fn, step = _catmull_rom_weights, 1
    elif basis_key == "bezier":
        weight_fn, step = _bezier_weights, 3
    else:
        weight_fn, step = _bspline_weights, 1

    out_counts: list[int] = []
    out_points: list[Point] = []
    out_widths: list[float] = []
    out_uvs: list[UV] | None = [] if root_uvs is not None else None
    out_colors: list[Color] | None = [] if colors is not None else None
    out_color_interp = color_interpolation

    p_off = 0
    w_off = 0
    c_off = 0
    w_interp = str(widths_interpolation).lower()
    c_interp = str(color_interpolation).lower()
    scale = max(0.0, float(width_scale))

    for idx, raw_count in enumerate(counts):
        cnt = int(raw_count)
        strand_pts = points[p_off:p_off + cnt]
        p_off += cnt

        if w_interp == "vertex":
            strand_w = widths[w_off:w_off + cnt]
            w_off += cnt
        elif w_interp == "varying":
            v_cnt = max(0, (cnt - 3) // step + 1) if (is_cubic and cnt >= 4) else cnt
            strand_w = widths[w_off:w_off + v_cnt]
            w_off += v_cnt
        elif w_interp == "uniform":
            strand_w = [widths[idx]] if idx < len(widths) else [_DEFAULT_MTOA_CURVE_WIDTH]
        elif w_interp == "constant":
            strand_w = [widths[0]] if widths else [_DEFAULT_MTOA_CURVE_WIDTH]
        else:
            strand_w = []

        strand_col = None
        if colors is not None:
            if c_interp == "vertex":
                strand_col = colors[c_off:c_off + cnt]
                c_off += cnt
            elif c_interp == "varying":
                v_cnt = max(0, (cnt - 3) // step + 1) if (is_cubic and cnt >= 4) else cnt
                strand_col = colors[c_off:c_off + v_cnt]
                c_off += v_cnt
            elif c_interp == "uniform":
                strand_col = [colors[idx]] if idx < len(colors) else [(1.0, 1.0, 1.0)]
            elif c_interp == "constant":
                strand_col = [colors[0]] if colors else [(1.0, 1.0, 1.0)]

        if is_cubic and cnt >= 2:
            eval_pts = strand_pts
            eval_w = strand_w
            if str(wrap).lower() == "pinned" and basis_key in ("bspline", "catmullrom"):
                pad = 2 if basis_key == "bspline" else 1
                eval_pts = [eval_pts[0]] * pad + list(eval_pts) + [eval_pts[-1]] * pad
                if w_interp == "vertex" and len(eval_w) == cnt:
                    eval_w = [eval_w[0]] * pad + list(eval_w) + [eval_w[-1]] * pad
            pts, ws = _eval_cubic_strand(
                eval_pts, eval_w, weight_fn, step=step,
                widths_interpolation=w_interp, samples_per_span=samples_per_span,
            )
        else:
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in strand_pts]
            ws = _expand_linear_widths(len(pts), strand_w, w_interp)

        if len(pts) < 2:
            continue

        out_counts.append(len(pts))
        out_points.extend(pts)
        out_widths.extend(w * scale for w in ws)
        if out_uvs is not None:
            uv = root_uvs[idx] if idx < len(root_uvs) else (0.0, 0.0)
            out_uvs.append((float(uv[0]), float(uv[1])))
        if out_colors is not None and strand_col is not None:
            if c_interp in ("uniform", "constant"):
                c = strand_col[0]
                out_colors.append((float(c[0]), float(c[1]), float(c[2])))
                out_color_interp = "uniform"
            elif is_cubic and cnt >= 4:
                c_pts, _ = _eval_cubic_strand(
                    strand_col, [1.0] * len(strand_col), weight_fn, step=step,
                    widths_interpolation="vertex" if c_interp == "vertex" else "varying",
                    samples_per_span=samples_per_span,
                )
                if len(c_pts) == len(pts):
                    out_colors.extend(c_pts)
                else:
                    c0 = strand_col[0]
                    out_colors.extend([(float(c0[0]), float(c0[1]), float(c0[2]))] * len(pts))
                out_color_interp = "vertex"
            else:
                if len(strand_col) == len(pts):
                    out_colors.extend((float(c[0]), float(c[1]), float(c[2])) for c in strand_col)
                else:
                    c0 = strand_col[0]
                    out_colors.extend([(float(c0[0]), float(c0[1]), float(c0[2]))] * len(pts))
                out_color_interp = "vertex"

    return HairData(
        counts=out_counts,
        points=out_points,
        widths=out_widths,
        root_uvs=out_uvs if out_uvs is not None else None,
        colors=out_colors if out_colors is not None else None,
        color_interpolation=out_color_interp,
        source_kind=source_kind,
    )


def evaluate_maya_ramp(entries: Sequence[tuple[float, float | Color, int]], t: float):
    """Evaluate a Maya ramp attribute (sorted/unsorted ``(position, value, interp)`` entries) at ``t``.

    Interpolation codes follow Maya's ramp enum: 0=None, 1=Linear, 2=Smooth, 3=Spline.
    Works for both float ramps (``hairWidthScale``) and RGB colour ramps (``hairColorScale``).
    """
    if not entries:
        return 1.0
    ordered = sorted(entries, key=lambda e: float(e[0]))
    is_vec = isinstance(ordered[0][1], (tuple, list))

    def _val(v):
        return tuple(float(c) for c in v) if is_vec else float(v)

    if len(ordered) == 1 or t <= ordered[0][0]:
        return _val(ordered[0][1])
    if t >= ordered[-1][0]:
        return _val(ordered[-1][1])

    idx = 0
    for i in range(len(ordered) - 1):
        if ordered[i][0] <= t <= ordered[i + 1][0]:
            idx = i
            break
    p0, v0_raw, interp = float(ordered[idx][0]), _val(ordered[idx][1]), int(ordered[idx][2])
    p1, v1_raw = float(ordered[idx + 1][0]), _val(ordered[idx + 1][1])
    span = p1 - p0
    if span <= 1e-12 or interp == 0:
        return v0_raw
    u = _clamp((t - p0) / span, 0.0, 1.0)
    if interp == 2:  # Smoothstep
        u = u * u * (3.0 - 2.0 * u)
    elif interp == 3:  # Catmull-Rom spline
        vm1 = _val(ordered[max(0, idx - 1)][1])
        v2 = _val(ordered[min(len(ordered) - 1, idx + 2)][1])
        w0, w1, w2, w3 = _catmull_rom_weights(u)
        if is_vec:
            return tuple(w0 * a + w1 * b + w2 * c + w3 * d for a, b, c, d in zip(vm1, v0_raw, v1_raw, v2))
        return w0 * vm1 + w1 * v0_raw + w2 * v1_raw + w3 * v2
    if is_vec:
        return tuple(a + (b - a) * u for a, b in zip(v0_raw, v1_raw))
    return v0_raw + (v1_raw - v0_raw) * u


def nurbs_curve_should_render(attrs: dict, *, role: str = "standalone", has_visible_pfx: bool = False) -> bool:
    """Whether a visible Maya ``nurbsCurve`` should render in Cycles.

    - ``aiRenderCurve=True`` or Moldavite's ``silicaRenderCurve=True`` always renders (MtoA rule).
    - ``role == "guide"`` (follicle ``startPosition`` / ``restPosition``): skipped unless one of those.
    - ``role == "output"`` (follicle ``outCurve``): skipped when the hairSystem has a visible
      ``pfxHair`` (MtoA renders ``pfxHair`` instead); rendered when no visible ``pfxHair`` exists.
    - ``role == "standalone"``: skipped, as in Arnold. Rig controls are standalone curves, and the
      production test of 30 Nov 2026 found them drawn around every rigged character.
    """
    if bool(attrs.get("aiRenderCurve", False)) or bool(attrs.get("silicaRenderCurve", False)):
        return True
    if role == "guide":
        return False
    if role == "output":
        return not has_visible_pfx
    return False


def nurbs_curve_widths(
    attrs: dict,
    fractions: Sequence[float],
    *,
    silica_radii: Sequence[float] | None = None,
    has_silica_override: bool = False,
    hair_system_width: float | None = None,
    hair_width_ramp: Sequence[tuple[float, float, int]] | None = None,
) -> list[float]:
    """Per-vertex USD diameters (widths) for a ``nurbsCurve``.

    Precedence:
      1. Explicit ``silicaCurveRadius`` / ``silicaCurveTipRadius`` / ``silicaCurveTaper`` on the curve.
      2. MtoA ``aiRenderCurve=True`` -> constant ``aiCurveWidth`` (default 0.01).
      3. ``hairSystem`` output curve -> ``hair_system_width * hairWidthScale(f)``.
      4. Default Moldavite fallback (``2 * silica_radii``).
    """
    if has_silica_override and silica_radii is not None:
        return [max(1e-5, 2.0 * float(r)) for r in silica_radii]
    if bool(attrs.get("aiRenderCurve", False)):
        width = max(1e-5, float(attrs.get("aiCurveWidth", _DEFAULT_MTOA_CURVE_WIDTH)))
        return [width for _ in fractions]
    if hair_system_width is not None:
        base_w = max(1e-5, float(hair_system_width))
        if hair_width_ramp:
            return [max(0.0, base_w * float(evaluate_maya_ramp(hair_width_ramp, f))) for f in fractions]
        return [base_w for _ in fractions]
    if silica_radii is not None:
        return [max(1e-5, 2.0 * float(r)) for r in silica_radii]
    return [_DEFAULT_MTOA_CURVE_WIDTH for _ in fractions]


# ---------------------------------------------------------------------------
# Pure-Python Ogawa Alembic (.abc) ICurves fallback reader
# ---------------------------------------------------------------------------

_OGAWA_MAGIC = b"Ogawa"
_OGAWA_DATA_MASK = 1 << 63
_POD_STRUCT = {
    0: ("B", 1),   # bool
    1: ("B", 1),   # uint8
    2: ("b", 1),   # int8
    3: ("H", 2),   # uint16
    4: ("h", 2),   # int16
    5: ("I", 4),   # uint32
    6: ("i", 4),   # int32
    7: ("Q", 8),   # uint64
    8: ("q", 8),   # int64
    10: ("f", 4),  # float32
    11: ("d", 8),  # float64
}
_ABC_CURVE_TYPES = {0: "cubic", 1: "linear"}
_ABC_CURVE_BASES = {1: "bezier", 2: "bspline", 3: "catmullRom", 4: "hermite", 5: "power"}


class _OgawaFile:
    """Minimal read-only Ogawa container reader (no external dependencies)."""

    def __init__(self, raw: bytes):
        if len(raw) < 16 or raw[:5] != _OGAWA_MAGIC:
            raise ValueError("Not an Ogawa Alembic file")
        self.raw = raw
        self.root_offset = struct.unpack_from("<Q", raw, 8)[0]

    def read_group(self, entry: int) -> list[int]:
        if entry == 0 or (entry & _OGAWA_DATA_MASK):
            return []
        count = struct.unpack_from("<Q", self.raw, entry)[0]
        if count == 0:
            return []
        return list(struct.unpack_from(f"<{count}Q", self.raw, entry + 8))

    def read_data(self, entry: int) -> bytes:
        if entry == 0 or not (entry & _OGAWA_DATA_MASK):
            return b""
        off = entry & ~_OGAWA_DATA_MASK
        size = struct.unpack_from("<Q", self.raw, off)[0]
        return self.raw[off + 8:off + 8 + size]


def _read_sized_uint(buf: bytes, pos: int, hint: int) -> tuple[int, int]:
    if hint == 0:
        return buf[pos], pos + 1
    if hint == 1:
        return struct.unpack_from("<H", buf, pos)[0], pos + 2
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _parse_indexed_metadata(data: bytes) -> list[str]:
    out = [""]
    pos = 0
    while pos + 4 <= len(data):
        length = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        out.append(data[pos:pos + length].decode("utf-8", errors="replace"))
        pos += length
    return out


def _parse_prop_headers(data: bytes, indexed_meta: list[str]) -> list[dict]:
    props = []
    pos = 0
    end = len(data)
    while pos + 4 <= end:
        info = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        prop_type = info & 0x3
        size_hint = (info >> 2) & 0x3
        pod = (info >> 4) & 0xF
        has_ts = bool(info & 0x100)
        has_changed = bool(info & 0x200)
        is_zero_fl = bool(info & 0x800)
        extent = (info >> 12) & 0xFF
        meta_idx = (info >> 20) & 0xFF

        if prop_type != 0:
            _next_sample, pos = _read_sized_uint(data, pos, size_hint)
            if has_changed:
                _first_ch, pos = _read_sized_uint(data, pos, size_hint)
                _last_ch, pos = _read_sized_uint(data, pos, size_hint)
            elif not is_zero_fl:
                pass
            if has_ts:
                _ts_idx, pos = _read_sized_uint(data, pos, size_hint)

        name_len, pos = _read_sized_uint(data, pos, size_hint)
        name = data[pos:pos + name_len].decode("utf-8", errors="replace")
        pos += name_len

        if meta_idx == 0xFF:
            meta_len, pos = _read_sized_uint(data, pos, size_hint)
            meta = data[pos:pos + meta_len].decode("utf-8", errors="replace")
            pos += meta_len
        elif meta_idx < len(indexed_meta):
            meta = indexed_meta[meta_idx]
        else:
            meta = ""

        props.append({
            "name": name,
            "type": prop_type,
            "pod": pod,
            "extent": extent,
            "meta": meta,
        })
    return props


def _parse_object_headers(data: bytes, indexed_meta: list[str]) -> list[tuple[str, str]]:
    objs = []
    pos = 0
    end = len(data)
    while pos + 4 <= end:
        name_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        name = data[pos:pos + name_len].decode("utf-8", errors="replace")
        pos += name_len
        if pos >= end:
            break
        meta_idx = data[pos]
        pos += 1
        if meta_idx == 0xFF:
            meta_len = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            meta = data[pos:pos + meta_len].decode("utf-8", errors="replace")
            pos += meta_len
        elif meta_idx < len(indexed_meta):
            meta = indexed_meta[meta_idx]
        else:
            meta = ""
        objs.append((name, meta))
    return objs


def _read_abc_array(ogawa: _OgawaFile, group_entry: int, pod: int, extent: int, *, sample: int = 0) -> list:
    children = ogawa.read_group(group_entry)
    if not children or pod not in _POD_STRUCT:
        return []
    idx = min(sample * 2, max(0, len(children) - 2))
    raw = ogawa.read_data(children[idx])
    if len(raw) <= 16:
        return []
    payload = raw[16:]  # 16-byte Ogawa hash prefix
    fmt, elem_size = _POD_STRUCT[pod]
    count = len(payload) // elem_size
    values = struct.unpack_from(f"<{count}{fmt}", payload, 0)
    if extent <= 1:
        return list(values)
    n_tuples = count // extent
    return [tuple(values[i * extent:(i + 1) * extent]) for i in range(n_tuples)]


def _read_abc_scalar(ogawa: _OgawaFile, group_entry: int, pod: int, extent: int, *, sample: int = 0) -> list:
    children = ogawa.read_group(group_entry)
    if not children or pod not in _POD_STRUCT:
        return []
    idx = min(sample, len(children) - 1)
    raw = ogawa.read_data(children[idx])
    if len(raw) <= 16:
        return []
    payload = raw[16:]
    fmt, elem_size = _POD_STRUCT[pod]
    count = min(extent, len(payload) // elem_size) if extent > 0 else len(payload) // elem_size
    return list(struct.unpack_from(f"<{count}{fmt}", payload, 0))


def _compound_children(ogawa: _OgawaFile, group_entry: int, indexed_meta: list[str]) -> dict[str, tuple[dict, int]]:
    children = ogawa.read_group(group_entry)
    if len(children) < 2:
        return {}
    headers = _parse_prop_headers(ogawa.read_data(children[-1]), indexed_meta)
    return {
        hdr["name"]: (hdr, children[i])
        for i, hdr in enumerate(headers)
        if i < len(children) - 1
    }


def _read_geom_param(ogawa: _OgawaFile, group_entry: int, meta: str, indexed_meta: list[str]):
    """Read an Alembic GeomParam compound (``.vals`` + optional ``.indices``) and its USD interpolation."""
    scope = "vertex"
    for item in meta.split(";"):
        if item.startswith("geoScope="):
            code = item.split("=", 1)[1].strip()
            scope = {
                "con": "constant", "uni": "uniform", "var": "varying",
                "vtx": "vertex", "fvr": "faceVarying",
            }.get(code, "vertex")
    sub = _compound_children(ogawa, group_entry, indexed_meta)
    if ".vals" not in sub:
        return None, scope
    vhdr, ventry = sub[".vals"]
    vals = _read_abc_array(ogawa, ventry, vhdr["pod"], max(1, vhdr["extent"]))
    if ".indices" in sub:
        ihdr, ientry = sub[".indices"]
        indices = _read_abc_array(ogawa, ientry, ihdr["pod"], 1)
        if indices:
            vals = [vals[i] for i in indices if 0 <= i < len(vals)]
    return vals, scope


def read_ogawa_curves(path: str | Path) -> list[dict]:
    """Read all ``ICurves`` schemas from an Ogawa Alembic file in pure Python.

    Returns a list of dicts with keys: ``name``, ``counts``, ``points``, ``widths``,
    ``widths_interpolation``, ``curve_type``, ``basis``, ``root_uvs``, ``colors``,
    ``color_interpolation``. Used as a fallback when MayaUSD's ``usdAbc`` plugin is unavailable.
    """
    raw = Path(path).read_bytes()
    ogawa = _OgawaFile(raw)
    root_children = ogawa.read_group(ogawa.root_offset)
    if len(root_children) < 4:
        return []
    indexed_meta = _parse_indexed_metadata(ogawa.read_data(root_children[3]))
    found: list[dict] = []

    def walk(obj_entry: int, obj_name: str, obj_meta: str) -> None:
        children = ogawa.read_group(obj_entry)
        if not children:
            return
        props_entry = children[0]
        if "AbcGeom_Curve" in obj_meta or ".geom" in _compound_children(ogawa, props_entry, indexed_meta):
            top_props = _compound_children(ogawa, props_entry, indexed_meta)
            geom_pair = top_props.get(".geom")
            if geom_pair is not None and geom_pair[0]["type"] == 0:
                geom = _compound_children(ogawa, geom_pair[1], indexed_meta)
                if "P" in geom and "nVertices" in geom:
                    phdr, pentry = geom["P"]
                    nhdr, nentry = geom["nVertices"]
                    pts = _read_abc_array(ogawa, pentry, phdr["pod"], max(3, phdr["extent"]))
                    counts = _read_abc_array(ogawa, nentry, nhdr["pod"], 1)
                    curve_type, basis = "linear", "bspline"
                    if "curveBasisAndType" in geom:
                        bhdr, bentry = geom["curveBasisAndType"]
                        bt = _read_abc_scalar(ogawa, bentry, bhdr["pod"], max(3, bhdr["extent"]))
                        if len(bt) >= 3:
                            curve_type = _ABC_CURVE_TYPES.get(bt[0], "linear")
                            basis = _ABC_CURVE_BASES.get(bt[2], "bspline")
                    widths: list[float] = []
                    widths_interp = "vertex"
                    if "width" in geom:
                        whdr, wentry = geom["width"]
                        if whdr["type"] == 0:
                            w_vals, widths_interp = _read_geom_param(ogawa, wentry, whdr["meta"], indexed_meta)
                            widths = w_vals or []
                        else:
                            widths = _read_abc_array(ogawa, wentry, whdr["pod"], 1)
                    root_uvs = None
                    if "uv" in geom:
                        uhdr, uentry = geom["uv"]
                        if uhdr["type"] == 0:
                            u_vals, u_scope = _read_geom_param(ogawa, uentry, uhdr["meta"], indexed_meta)
                            if u_vals:
                                root_uvs = _normalize_root_uvs(u_vals, counts, u_scope)
                    colors = None
                    color_interp = "uniform"
                    if ".arbGeomParams" in geom and geom[".arbGeomParams"][0]["type"] == 0:
                        arb = _compound_children(ogawa, geom[".arbGeomParams"][1], indexed_meta)
                        if root_uvs is None:
                            for uv_name in ("groom_root_uv", "root_uv", "rootUV", "uv", "st"):
                                if uv_name in arb:
                                    uhdr, uentry = arb[uv_name]
                                    u_vals, u_scope = (
                                        _read_geom_param(ogawa, uentry, uhdr["meta"], indexed_meta)
                                        if uhdr["type"] == 0
                                        else (_read_abc_array(ogawa, uentry, uhdr["pod"], max(2, uhdr["extent"])), "uniform")
                                    )
                                    if u_vals:
                                        root_uvs = _normalize_root_uvs(u_vals, counts, u_scope)
                                        break
                        for col_name in ("groom_color", "displayColor", "color", "hairColor", "Cd"):
                            if col_name in arb:
                                chdr, centry = arb[col_name]
                                c_vals, c_scope = (
                                    _read_geom_param(ogawa, centry, chdr["meta"], indexed_meta)
                                    if chdr["type"] == 0
                                    else (_read_abc_array(ogawa, centry, chdr["pod"], max(3, chdr["extent"])), "uniform")
                                )
                                if c_vals:
                                    colors = c_vals
                                    color_interp = c_scope
                                    break
                    found.append({
                        "name": obj_name,
                        "counts": counts,
                        "points": pts,
                        "widths": widths,
                        "widths_interpolation": widths_interp,
                        "curve_type": curve_type,
                        "basis": basis,
                        "root_uvs": root_uvs,
                        "colors": colors,
                        "color_interpolation": color_interp,
                    })
        if len(children) >= 3:
            headers = _parse_object_headers(ogawa.read_data(children[-1]), indexed_meta)
            for i, (cname, cmeta) in enumerate(headers):
                if 1 + i < len(children) - 1:
                    walk(children[1 + i], cname, cmeta)

    walk(root_children[2], "/", "")
    return found


def _normalize_root_uvs(uvs: Sequence[UV], counts: Sequence[int], interpolation: str) -> list[UV] | None:
    """Convert uniform, constant, or per-vertex UVs into one root (u, v) per strand."""
    n_curves = len(counts)
    if not uvs or n_curves == 0:
        return None
    if interpolation == "uniform" and len(uvs) == n_curves:
        return [(float(u[0]), float(u[1])) for u in uvs]
    if len(uvs) == n_curves:
        return [(float(u[0]), float(u[1])) for u in uvs]
    if interpolation == "constant" and len(uvs) == 1:
        u0 = (float(uvs[0][0]), float(uvs[0][1]))
        return [u0] * n_curves
    if len(uvs) == sum(counts):
        out: list[UV] = []
        off = 0
        for c in counts:
            u0 = uvs[off]
            out.append((float(u0[0]), float(u0[1])))
            off += int(c)
        return out
    return None


# ---------------------------------------------------------------------------
# Maya / USD extraction & authoring (requires maya.cmds / pxr at call time)
# ---------------------------------------------------------------------------


def _attr(cmds, node: str, attr: str, default=None):
    if not cmds.attributeQuery(attr, node=node, exists=True):
        return default
    value = cmds.getAttr(f"{node}.{attr}")
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def _shape_shading_group(cmds, shape: str) -> str | None:
    sgs = cmds.listConnections(shape, type="shadingEngine", source=False, destination=True) or []
    seen = list(dict.fromkeys(sgs))
    non_default = [sg for sg in seen if sg != "initialShadingGroup"]
    if non_default:
        return non_default[0]
    return seen[0] if seen else None


def _connected_shader(cmds, node: str, attr: str) -> str | None:
    if not cmds.attributeQuery(attr, node=node, exists=True):
        return None
    sources = cmds.listConnections(f"{node}.{attr}", source=True, destination=False) or []
    return sources[0] if sources else None


def read_ramp_entries(cmds, node: str, attr: str, *, is_color: bool = False) -> list[tuple[float, float | Color, int]]:
    """Read a Maya ramp multi-attribute (e.g. ``hairSystem.hairWidthScale`` or ``hairColorScale``)."""
    if not cmds.attributeQuery(attr, node=node, exists=True):
        return []
    indices = cmds.getAttr(f"{node}.{attr}", multiIndices=True) or []
    entries = []
    val_suffix = f"{attr}_Color" if is_color else f"{attr}_FloatValue"
    for idx in indices:
        base = f"{node}.{attr}[{idx}]"
        pos = float(cmds.getAttr(f"{base}.{attr}_Position"))
        raw = cmds.getAttr(f"{base}.{val_suffix}")
        val = tuple(float(c) for c in raw[0]) if is_color and isinstance(raw, list) else (
            tuple(float(c) for c in raw) if is_color else float(raw)
        )
        interp = int(cmds.getAttr(f"{base}.{attr}_Interp"))
        entries.append((pos, val, interp))
    return entries


def _hair_system_of_pfx(cmds, pfx_shape: str) -> str | None:
    sources = cmds.listConnections(f"{pfx_shape}.renderHairs", source=True, destination=False, shapes=True, type="hairSystem") or []
    return sources[0] if sources else None


def _visible_pfx_for_hair_system(cmds, hair_system: str) -> bool:
    import maya.api.OpenMaya as om2
    import maya_scene

    pfx_nodes = cmds.listConnections(f"{hair_system}.outputRenderHairs", source=False, destination=True, shapes=True, type="pfxHair") or []
    if not pfx_nodes:
        return False
    members = maya_scene.get_active_render_layer_members()
    for node in dict.fromkeys(pfx_nodes):
        for path in cmds.ls(node, long=True, allPaths=True) or []:
            try:
                sel = om2.MSelectionList()
                sel.add(path)
                if maya_scene.is_dag_visible(sel.getDagPath(0), members):
                    return True
            except RuntimeError:
                continue
    return False


def nurbs_curve_follicle_info(cmds, shape: str) -> dict:
    """Inspect whether ``nurbsCurve`` shape belongs to an nHair ``follicle`` / ``hairSystem``.

    Returns ``{"role": "standalone"|"guide"|"output", "follicle": str|None,
    "hair_system": str|None, "has_visible_pfx": bool}``.
    """
    info = {"role": "standalone", "follicle": None, "hair_system": None, "has_visible_pfx": False}
    # Output curve: follicle.outCurve -> curveShape.create
    if cmds.attributeQuery("create", node=shape, exists=True):
        follicles = cmds.listConnections(f"{shape}.create", source=True, destination=False, shapes=True, type="follicle") or []
        if follicles:
            follicle = follicles[0]
            hs_list = cmds.listConnections(f"{follicle}.outHair", source=False, destination=True, shapes=True, type="hairSystem") or []
            if not hs_list:
                hs_list = cmds.listConnections(f"{follicle}.currentPosition", source=True, destination=False, shapes=True, type="hairSystem") or []
            hair_system = hs_list[0] if hs_list else None
            info["role"] = "output"
            info["follicle"] = follicle
            info["hair_system"] = hair_system
            info["has_visible_pfx"] = bool(hair_system and _visible_pfx_for_hair_system(cmds, hair_system))
            return info
    # Guide/start/rest curve: curveShape.local / worldSpace -> follicle.startPosition / restPosition
    dests = cmds.listConnections(shape, source=False, destination=True, plugs=True, shapes=True, type="follicle") or []
    for dst in dests:
        leaf = dst.split(".", 1)[1].split("[")[0]
        if leaf in ("startPosition", "restPosition"):
            follicle = dst.split(".", 1)[0]
            hs_list = cmds.listConnections(f"{follicle}.outHair", source=False, destination=True, shapes=True, type="hairSystem") or []
            info["role"] = "guide"
            info["follicle"] = follicle
            info["hair_system"] = hs_list[0] if hs_list else None
            return info
    return info


def nurbs_curve_attrs(cmds, shape: str) -> dict:
    """Read MtoA / Moldavite curve attributes from a ``nurbsCurve`` shape."""
    out = {}
    for attr in ("aiRenderCurve", "aiCurveWidth", "aiSampleRate", "aiOverrideShader", "aiMode", "aiMinPixelWidth"):
        if cmds.attributeQuery(attr, node=shape, exists=True):
            out[attr] = _attr(cmds, shape, attr)
    # Moldavite's own render switch (Attribute Editor "Render in Moldavite"), on the shape or its transform.
    try:
        transform = (cmds.listRelatives(shape, parent=True, fullPath=True) or [None])[0]
    except Exception:
        transform = shape.rsplit("|", 1)[0] if "|" in shape else None
    for node in (shape, transform):
        if node and cmds.attributeQuery("silicaRenderCurve", node=node, exists=True):
            if bool(_attr(cmds, node, "silicaRenderCurve")):
                out["silicaRenderCurve"] = True
                break
    return out


def _has_silica_curve_override(cmds, shape: str, transform: str) -> bool:
    for node in (shape, transform):
        if not node:
            continue
        for attr in ("silicaCurveRadius", "silicaCurveTipRadius", "silicaCurveTaper"):
            if cmds.attributeQuery(attr, node=node, exists=True):
                return True
    return False


def nurbs_curve_hair_data(cmds, shape: str, *, space=None, info: dict | None = None) -> HairData | None:
    """Sample a Maya ``nurbsCurve`` into ``HairData`` using MtoA, hairSystem, or Moldavite defaults."""
    import maya.api.OpenMaya as om2
    import maya_scene
    import nurbs_curves

    info = info if info is not None else nurbs_curve_follicle_info(cmds, shape)
    attrs = nurbs_curve_attrs(cmds, shape)
    if not nurbs_curve_should_render(attrs, role=info["role"], has_visible_pfx=info["has_visible_pfx"]):
        return None

    selection = om2.MSelectionList()
    selection.add(shape)
    cfn = om2.MFnNurbsCurve(selection.getDagPath(0))
    bezier, fractions = maya_scene.curve_bezier_cvs(cfn, om2.MSpace.kObject if space is None else space)
    if len(bezier) < 4:
        return None
    sample_rate = int(attrs.get("aiSampleRate", 0) or 0) if attrs.get("aiRenderCurve") else 0
    per_seg = max(4, sample_rate * 2) if sample_rate > 0 else 12
    points, sampled_fracs = nurbs_curves.sample_bezier(bezier, fractions, per_seg)

    transform = shape.rsplit("|", 1)[0]
    has_silica = _has_silica_curve_override(cmds, shape, transform)
    silica_radii = maya_scene.curve_radii_at(shape, transform, sampled_fracs)

    hs = info.get("hair_system") if info["role"] == "output" else None
    hs_width = float(_attr(cmds, hs, "hairWidth", 0.01)) if hs else None
    hs_ramp = read_ramp_entries(cmds, hs, "hairWidthScale", is_color=False) if hs else None
    widths = nurbs_curve_widths(
        attrs, sampled_fracs, silica_radii=silica_radii, has_silica_override=has_silica,
        hair_system_width=hs_width, hair_width_ramp=hs_ramp,
    )

    root_uvs = None
    follicle = info.get("follicle")
    if follicle and cmds.attributeQuery("parameterU", node=follicle, exists=True):
        u = float(_attr(cmds, follicle, "parameterU", 0.0))
        v = float(_attr(cmds, follicle, "parameterV", 0.0))
        root_uvs = [(u, v)]

    colors = None
    color_interp = "uniform"
    if hs and not attrs.get("aiRenderCurve"):
        base_col = _rgb(_attr(cmds, hs, "hairColor", (0.3, 0.25, 0.2)))
        color_ramp = read_ramp_entries(cmds, hs, "hairColorScale", is_color=True)
        if color_ramp:
            colors = [
                tuple(bc * float(rc) for bc, rc in zip(base_col, evaluate_maya_ramp(color_ramp, f)))
                for f in sampled_fracs
            ]
            color_interp = "vertex"
        else:
            colors = [base_col]
            color_interp = "uniform"

    return HairData(
        counts=[len(points)],
        points=points,
        widths=widths,
        root_uvs=root_uvs,
        colors=colors,
        color_interpolation=color_interp,
        source_kind="hairSystem" if hs else "nurbsCurve",
    )


def _hair_system_scalp_meshes(cmds, hair_system: str) -> tuple[list[str], list[tuple[Point, UV]]]:
    """Return scalp mesh shapes and follicle ``(world_root, (u, v))`` fallbacks for a ``hairSystem``."""
    import maya.api.OpenMaya as om2

    follicles = cmds.listConnections(f"{hair_system}.inputHair", source=True, destination=False, shapes=True, type="follicle") or []
    meshes: list[str] = []
    fallback_roots: list[tuple[Point, UV]] = []
    for follicle in dict.fromkeys(follicles):
        for plug in ("inputMesh", "inputSurface"):
            if cmds.attributeQuery(plug, node=follicle, exists=True):
                connected = cmds.listConnections(f"{follicle}.{plug}", source=True, destination=False, shapes=True) or []
                for m in connected:
                    if cmds.nodeType(m) == "mesh":
                        long_m = (cmds.ls(m, long=True) or [m])[0]
                        if long_m not in meshes:
                            meshes.append(long_m)
        u = float(_attr(cmds, follicle, "parameterU", 0.0))
        v = float(_attr(cmds, follicle, "parameterV", 0.0))
        try:
            tr = (cmds.listRelatives(follicle, parent=True, fullPath=True) or [follicle])[0]
            sel = om2.MSelectionList()
            sel.add(tr)
            t = om2.MTransformationMatrix(sel.getDagPath(0).inclusiveMatrix()).translation(om2.MSpace.kWorld)
            fallback_roots.append(((float(t.x), float(t.y), float(t.z)), (u, v)))
        except Exception:
            fallback_roots.append(((0.0, 0.0, 0.0), (u, v)))
    return meshes, fallback_roots


def _scalp_root_uvs(
    roots_world: Sequence[Point],
    scalp_meshes: Sequence[str],
    fallback_roots: Sequence[tuple[Point, UV]] = (),
) -> list[UV] | None:
    """Compute scalp root UVs for each strand root point via ``MFnMesh.getUVAtPoint``."""
    if not roots_world:
        return None
    if scalp_meshes:
        import maya.api.OpenMaya as om2

        mesh_fns = []
        for mesh in scalp_meshes:
            try:
                sel = om2.MSelectionList()
                sel.add(mesh)
                mesh_fns.append(om2.MFnMesh(sel.getDagPath(0)))
            except Exception:
                continue
        if mesh_fns:
            uvs: list[UV] = []
            for rx, ry, rz in roots_world:
                pt = om2.MPoint(rx, ry, rz)
                best_uv = (0.0, 0.0)
                best_d2 = float("inf")
                for fn in mesh_fns:
                    try:
                        closest, _face = fn.getClosestPoint(pt, om2.MSpace.kWorld)
                        dx, dy, dz = closest.x - rx, closest.y - ry, closest.z - rz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best_d2:
                            u, v, _ = fn.getUVAtPoint(closest, om2.MSpace.kWorld)
                            best_uv = (float(u), float(v))
                            best_d2 = d2
                    except Exception:
                        continue
                uvs.append(best_uv)
            return uvs
    if fallback_roots:
        uvs = []
        for rx, ry, rz in roots_world:
            best_uv = fallback_roots[0][1]
            best_d2 = float("inf")
            for (fx, fy, fz), fuv in fallback_roots:
                d2 = (fx - rx) ** 2 + (fy - ry) ** 2 + (fz - rz) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_uv = fuv
            uvs.append(best_uv)
        return uvs
    return None


def extract_pfx_hair(cmds, shape: str) -> tuple[HairData | None, list[str]]:
    """Extract render hairs from a Maya ``pfxHair`` shape via ``MFnPfxGeometry.getLineData``.

    Returns ``(HairData | None, warnings)``. ``MRenderLine.getWidth()`` returns the full strand
    width (hairSystem.hairWidth * hairWidthScale), measured against MtoA/Arnold, which writes ``radius = width / 2``;
    so USD ``widths`` (diameters) are ``width * aiWidthScale``.
    """
    import maya.api.OpenMaya as om2
    import maya.OpenMaya as om1
    import maya.OpenMayaFX as omfx

    warnings: list[str] = []
    sel = om1.MSelectionList()
    try:
        sel.add(shape)
        dag = om1.MDagPath()
        sel.getDagPath(0, dag)
        pfx = omfx.MFnPfxGeometry(dag)
    except Exception as exc:
        warnings.append(f"{shape}: could not read pfxHair geometry ({exc})")
        return None, warnings

    hair_system = _hair_system_of_pfx(cmds, shape)
    width_scale = 1.0
    if hair_system and cmds.attributeQuery("aiWidthScale", node=hair_system, exists=True):
        width_scale = max(0.0, float(_attr(cmds, hair_system, "aiWidthScale", 1.0)))

    main_lines = omfx.MRenderLineArray()
    leaf_lines = omfx.MRenderLineArray()
    flower_lines = omfx.MRenderLineArray()
    try:
        pfx.getLineData(
            main_lines, leaf_lines, flower_lines,
            True,   # lines
            False,  # twist
            True,   # width (full strand width)
            False,  # flatness
            True,   # parameter
            True,   # color
            False,  # incandescence
            False,  # transparency
            False,  # worldSpace (False -> local space of pfxHair shape)
        )
        num_lines = main_lines.length()
        if num_lines == 0:
            return None, warnings

        # World matrix for converting strand roots to world space for scalp UV lookup.
        sel2 = om2.MSelectionList()
        sel2.add(shape)
        world_mat = sel2.getDagPath(0).inclusiveMatrix()

        counts: list[int] = []
        points: list[Point] = []
        widths: list[float] = []
        colors: list[Color] = []
        roots_world: list[Point] = []
        has_colors = True

        for i in range(num_lines):
            line = main_lines.renderLine(i)
            verts = line.getLine()
            n_verts = verts.length()
            if n_verts < 2:
                continue
            rad_arr = line.getWidth()
            col_arr = line.getColor()
            counts.append(n_verts)
            for j in range(n_verts):
                v = verts[j]
                points.append((float(v.x), float(v.y), float(v.z)))
                r = float(rad_arr[j]) if j < rad_arr.length() else _DEFAULT_MTOA_CURVE_WIDTH
                widths.append(max(0.0, r * width_scale))
                if has_colors:
                    if j < col_arr.length():
                        c = col_arr[j]
                        colors.append((float(c.x), float(c.y), float(c.z)))
                    else:
                        has_colors = False
            v0 = verts[0]
            wp = om2.MPoint(v0.x, v0.y, v0.z) * world_mat
            roots_world.append((float(wp.x), float(wp.y), float(wp.z)))
    finally:
        for arr in (main_lines, leaf_lines, flower_lines):
            try:
                arr.deleteArray()
            except Exception:
                pass

    if not counts:
        return None, warnings

    root_uvs = None
    if hair_system:
        scalp_meshes, fallback_roots = _hair_system_scalp_meshes(cmds, hair_system)
        root_uvs = _scalp_root_uvs(roots_world, scalp_meshes, fallback_roots)

    return HairData(
        counts=counts,
        points=points,
        widths=widths,
        root_uvs=root_uvs,
        colors=colors if has_colors and len(colors) == len(points) else None,
        color_interpolation="vertex",
        source_kind="pfxHair",
    ), warnings


def _xgm_bound_meshes(cmds, shape: str) -> list[str]:
    """Find scalp meshes driving an ``xgmSplineDescription`` through upstream ``xgmSplineBase``."""
    history = cmds.listHistory(shape, pruneDagObjects=False) or []
    meshes: list[str] = []
    for node in history:
        if cmds.nodeType(node) != "xgmSplineBase":
            continue
        connected = cmds.listConnections(f"{node}.boundMesh", source=True, destination=False, shapes=True) or []
        for m in connected:
            if cmds.nodeType(m) == "mesh":
                long_m = (cmds.ls(m, long=True) or [m])[0]
                if long_m not in meshes:
                    meshes.append(long_m)
    return meshes


def _read_usd_basis_curves_from_stage(stage, *, samples_per_span: int, width_scale: float,
                                      pinned: bool = False) -> HairData | None:
    """Read the first non-empty ``UsdGeom.BasisCurves`` prim from an opened USD/Alembic stage.

    ``pinned`` evaluates the curves with end-point interpolation (USD ``wrap=pinned``) whatever the file says."""
    from pxr import Usd, UsdGeom

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.BasisCurves):
            continue
        bc = UsdGeom.BasisCurves(prim)
        time = Usd.TimeCode.EarliestTime()
        counts = bc.GetCurveVertexCountsAttr().Get(time)
        pts = bc.GetPointsAttr().Get(time)
        if not counts or not pts:
            continue
        widths = bc.GetWidthsAttr().Get(time) or []
        w_interp = bc.GetWidthsInterpolation() or "vertex"
        curve_type = bc.GetTypeAttr().Get() or "linear"
        basis = bc.GetBasisAttr().Get() or "bspline"
        wrap = "pinned" if pinned else (bc.GetWrapAttr().Get() or "nonperiodic")

        api = UsdGeom.PrimvarsAPI(prim)
        root_uvs = None
        for uv_name in ("uv", "st", "groom_root_uv", "root_uv", "rootUV"):
            pv = api.GetPrimvar(uv_name)
            if pv and pv.HasValue():
                vals = pv.ComputeFlattened(time)
                if vals:
                    root_uvs = _normalize_root_uvs(vals, counts, pv.GetInterpolation() or "uniform")
                    if root_uvs is not None:
                        break
        colors = None
        color_interp = "uniform"
        for col_name in ("groom_color", "displayColor", "color", "hairColor", "Cd"):
            pv = api.GetPrimvar(col_name)
            if pv and pv.HasValue():
                vals = pv.ComputeFlattened(time)
                if vals:
                    colors = [(float(c[0]), float(c[1]), float(c[2])) for c in vals]
                    color_interp = pv.GetInterpolation() or "uniform"
                    break

        return sample_basis_curves(
            counts,
            [(float(p[0]), float(p[1]), float(p[2])) for p in pts],
            [float(w) for w in widths],
            curve_type=str(curve_type),
            basis=str(basis),
            wrap=str(wrap),
            widths_interpolation=str(w_interp),
            samples_per_span=samples_per_span,
            root_uvs=root_uvs,
            colors=colors,
            color_interpolation=color_interp,
            width_scale=width_scale,
            source_kind="xgmSplineDescription",
        )
    return None


def extract_xgm_spline(
    cmds,
    shape: str,
    *,
    frame: float | None = None,
    samples_per_span: int = _DEFAULT_BSPLINE_SAMPLES,
) -> tuple[HairData | None, list[str]]:
    """Extract render splines from an XGen interactive groom (``xgmSplineDescription``).

    Uses XGen's ``cmds.xgmSplineCache(export=True, ...)`` to write an Ogawa Alembic file at the
    current frame, reads it via MayaUSD's ``Usd.Stage.Open`` (``usdAbc``) with ``read_ogawa_curves``
    as a pure-Python fallback, evaluates cubic B-spline CVs into linear keys with vertex widths,
    and ensures scalp root UVs are present.
    """
    from pxr import Usd
    import maya.api.OpenMaya as om2

    warnings: list[str] = []
    if not hasattr(cmds, "xgmSplineCache"):
        warnings.append(f"{shape}: xgmSplineCache command unavailable (is xgenToolkit loaded?)")
        return None, warnings

    current_frame = float(cmds.currentTime(query=True)) if frame is None else float(frame)
    transform = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
    # Note: xgmSplineDescription.widthScale scales rendered strand widths in Maya/MtoA.
    width_scale = max(0.0, float(_attr(cmds, shape, "widthScale", 1.0)))

    data: HairData | None = None
    with TemporaryDirectory(prefix="silica-xgm-") as tmp:
        abc_path = Path(tmp) / "xgm.abc"
        # -wfw (write final width): without it the cache holds one constant placeholder width (0.2) and the real
        # widths only as relative per-CV factors in user properties.
        job = f'-file "{abc_path}" -obj "{transform}" -df ogawa -fr {current_frame:g} {current_frame:g} -wfw'
        try:
            cmds.xgmSplineCache(export=True, j=job)
        except Exception as exc:
            # Retry with shape path if transform path was rejected.
            try:
                job_shape = f'-file "{abc_path}" -obj "{shape}" -df ogawa -fr {current_frame:g} {current_frame:g} -wfw'
                cmds.xgmSplineCache(export=True, j=job_shape)
            except Exception:
                warnings.append(f"{shape}: xgmSplineCache export failed ({exc})")
                return None, warnings

        if not abc_path.is_file() or abc_path.stat().st_size == 0:
            warnings.append(f"{shape}: xgmSplineCache wrote no Alembic curves")
            return None, warnings

        # XGen splines run from the scalp root to the tip (end-point interpolating, as Arnold renders them); the
        # Alembic file declares them plain nonperiodic B-splines, which would stop short of both ends, so
        # they are evaluated as pinned.
        # Primary: MayaUSD's usdAbc plugin.
        try:
            abc_stage = Usd.Stage.Open(str(abc_path))
            if abc_stage is not None:
                data = _read_usd_basis_curves_from_stage(
                    abc_stage, samples_per_span=samples_per_span, width_scale=width_scale,
                    pinned=True,
                )
        except Exception:
            data = None

        # Fallback: pure-Python Ogawa ICurves reader.
        if data is None:
            try:
                curves_list = read_ogawa_curves(abc_path)
            except Exception as exc:
                warnings.append(f"{shape}: could not read xgmSplineCache Alembic ({exc})")
                return None, warnings
            if curves_list:
                entry = curves_list[0]
                data = sample_basis_curves(
                    entry["counts"],
                    entry["points"],
                    entry["widths"],
                    curve_type=entry["curve_type"],
                    basis=entry["basis"],
                    widths_interpolation=entry["widths_interpolation"],
                    wrap="pinned",
                    samples_per_span=samples_per_span,
                    root_uvs=entry["root_uvs"],
                    colors=entry["colors"],
                    color_interpolation=entry["color_interpolation"],
                    width_scale=width_scale,
                    source_kind="xgmSplineDescription",
                )

    if data is None or not data.counts:
        return None, warnings

    # Fallback scalp root UV lookup when the Alembic cache did not carry root UVs.
    if data.root_uvs is None:
        bound_meshes = _xgm_bound_meshes(cmds, shape)
        if bound_meshes:
            try:
                sel = om2.MSelectionList()
                sel.add(shape)
                world_mat = sel.getDagPath(0).inclusiveMatrix()
                roots_world: list[Point] = []
                off = 0
                for cnt in data.counts:
                    p0 = data.points[off]
                    wp = om2.MPoint(p0[0], p0[1], p0[2]) * world_mat
                    roots_world.append((float(wp.x), float(wp.y), float(wp.z)))
                    off += cnt
                data.root_uvs = _scalp_root_uvs(roots_world, bound_meshes)
            except Exception:
                pass

    return data, warnings


def hair_shader_for_shape(cmds, shape: str) -> tuple[str | None, str | None]:
    """Resolve ``(shading_group, override_shader)`` for a curve/hair shape following MtoA rules.

    - ``nurbsCurve``: a shader connected to ``aiCurveShader`` (when ``aiOverrideShader`` exists it must be True), else shading group on
      the curve, else its driving ``hairSystem``'s shader (for output curves).
    - ``xgmSplineDescription``: ``aiHairShader`` when ``aiOverrideHair`` is True, else shading group.
    - ``pfxHair``: upstream ``hairSystem``'s ``aiHairShader`` when ``aiOverrideHair`` is True, else
      non-default shading group on ``pfxHair``, else shading group on ``hairSystem``.
    """
    kind = cmds.nodeType(shape)
    if kind == "nurbsCurve":
        # MtoA's nurbsCurve has no aiOverrideShader switch: a shader connected to aiCurveShader is the override.
        # (A build that does have the switch is honoured.)
        has_switch = cmds.attributeQuery("aiOverrideShader", node=shape, exists=True)
        if not has_switch or bool(_attr(cmds, shape, "aiOverrideShader", False)):
            shader = _connected_shader(cmds, shape, "aiCurveShader")
            if shader:
                return None, shader
        sg = _shape_shading_group(cmds, shape)
        if sg and sg != "initialShadingGroup":
            return sg, None
        info = nurbs_curve_follicle_info(cmds, shape)
        hs = info.get("hair_system")
        if hs:
            if bool(_attr(cmds, hs, "aiOverrideHair", False)):
                shader = _connected_shader(cmds, hs, "aiHairShader")
                if shader:
                    return None, shader
            hs_sg = _shape_shading_group(cmds, hs)
            if hs_sg and hs_sg != "initialShadingGroup":
                return hs_sg, None
        return sg, None

    if kind == "xgmSplineDescription":
        if bool(_attr(cmds, shape, "aiOverrideHair", False)):
            shader = _connected_shader(cmds, shape, "aiHairShader")
            if shader:
                return None, shader
        return _shape_shading_group(cmds, shape), None

    if kind == "pfxHair":
        hs = _hair_system_of_pfx(cmds, shape)
        if hs and bool(_attr(cmds, hs, "aiOverrideHair", False)):
            shader = _connected_shader(cmds, hs, "aiHairShader")
            if shader:
                return None, shader
        sg = _shape_shading_group(cmds, shape)
        if sg and sg != "initialShadingGroup":
            return sg, None
        if hs:
            hs_sg = _shape_shading_group(cmds, hs)
            if hs_sg and hs_sg != "initialShadingGroup":
                return hs_sg, None
        return sg, None

    return _shape_shading_group(cmds, shape), None


def author_hair_prim(prim, data: HairData) -> None:
    """Author a linear nonperiodic USD ``BasisCurves`` prim with vertex widths, uniform root UVs
    (``primvars:st`` -> Cycles ``ATTR_STD_UV``), and optional ``primvars:displayColor``."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    prim.SetTypeName("BasisCurves")
    curves = UsdGeom.BasisCurves(prim)
    curves.CreateTypeAttr(UsdGeom.Tokens.linear)
    curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr(Vt.IntArray([int(c) for c in data.counts]))
    curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in data.points]))
    curves.CreateWidthsAttr(Vt.FloatArray([float(w) for w in data.widths]))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    if data.points:
        lo = Gf.Vec3f(*[min(p[i] for p in data.points) for i in range(3)])
        hi = Gf.Vec3f(*[max(p[i] for p in data.points) for i in range(3)])
        curves.CreateExtentAttr(Vt.Vec3fArray([lo, hi]))

    api = UsdGeom.PrimvarsAPI(prim)
    if data.root_uvs is not None and len(data.root_uvs) == len(data.counts):
        st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.uniform)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(u, v) for u, v in data.root_uvs]))
    if data.colors is not None:
        interp = UsdGeom.Tokens.vertex if data.color_interpolation == "vertex" else UsdGeom.Tokens.uniform
        expected = len(data.points) if data.color_interpolation == "vertex" else len(data.counts)
        if len(data.colors) == expected:
            dc = api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, interp)
            dc.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in data.colors]))


def display_color_hair_params(*, model: str | None = None) -> dict:
    """Principled Hair BSDF params that drive hair colour from the ``displayColor`` primvar
    (used for ``pfxHair`` when no custom shading group or override shader is assigned)."""
    chosen = hair_model(model)
    params = {
        "model": chosen,
        "parametrization": "Direct coloring",
        "color": (0.8, 0.8, 0.8),
        "roughness": 0.3,
        "radial_roughness": 0.3,
        "ior": 1.55,
        "offset": math.radians(3.0),
        "_display_color_attribute": "displayColor",
    }
    if chosen == "Huang":
        params["aspect_ratio"] = 1.0
    return params


def active_hair_systems_with_pfx(cmds, pfx_shapes=None) -> set[str]:
    """Return the set of ``hairSystem`` nodes that have at least one visible ``pfxHair`` output."""
    if pfx_shapes is None:
        registered = set(cmds.allNodeTypes() or [])
        if "pfxHair" not in registered:
            return set()
        pfx_shapes = cmds.ls(type="pfxHair", long=True, allPaths=True, noIntermediate=True) or []
    active = set()
    for pfx in pfx_shapes:
        hs = _hair_system_of_pfx(cmds, pfx)
        if hs:
            active.add(hs)
    return active

