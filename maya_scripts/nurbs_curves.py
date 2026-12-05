"""Maya NURBS curves as cubic Bezier strands (pure Python, no Maya import).

A Maya curve can have non-uniform knots and clamped ends. Convert each span to cubic
Bezier form so those knots and endpoints are preserved when sampling points for Cycles.

Knots use Maya's convention (MFnNurbsCurve.knots()): numCVs + degree - 1 values, without the two
outermost knots of the textbook form; those never influence the curve on its domain. Periodic
curves come with their `degree` overlapping CVs, as cvPositions() returns them.

Non-rational degree 1-3 spans are reproduced exactly (one Bezier segment per span). Higher
degrees (Maya allows 5 and 7) and rational curves are approximated by cubic Hermite pieces, each
span halved until the pieces stay within TOLERANCE of the curve's size (at most 2**MAX_DEPTH
pieces). Rational CVs are Cartesian x, y, z plus weight w, as MFnNurbsCurve.cvPositions() returns
them.
"""

from __future__ import annotations

from collections.abc import Sequence

TOLERANCE = 1e-4  # of the diagonal of the control points' bounding box
MAX_DEPTH = 8

Point = tuple[float, float, float]


def _blossom(ctrl: Sequence[Sequence[float]], t: Sequence[float], span: int, degree: int, args: Sequence[float]) -> list[float]:
    """Blossom of the polynomial piece on knot span `span` at the `degree` parameters in `args`
    (de Boor's algorithm with a different parameter on each level)."""
    d = [list(ctrl[j]) for j in range(span - degree, span + 1)]
    for r in range(1, degree + 1):
        u = args[r - 1]
        for j in range(degree, r - 1, -1):
            k = span - degree + j
            denom = t[k + degree + 1 - r] - t[k]
            a = 0.0 if denom == 0.0 else (u - t[k]) / denom
            d[j] = [(1.0 - a) * p + a * q for p, q in zip(d[j - 1], d[j])]
    return d[degree]


def _point_and_derivative(ctrl, t, span: int, degree: int, u: float) -> tuple[list[float], list[float]]:
    """Value and first derivative of the span's polynomial piece at u (one-sided at the span ends)."""
    if degree == 0:
        return _blossom(ctrl, t, span, 0, ()), [0.0] * len(ctrl[0])
    a, b = t[span], t[span + 1]
    head = [u] * (degree - 1)
    value = _blossom(ctrl, t, span, degree, head + [u])
    to_b = _blossom(ctrl, t, span, degree, head + [b])
    to_a = _blossom(ctrl, t, span, degree, head + [a])
    scale = degree / (b - a)
    return value, [scale * (q - p) for p, q in zip(to_a, to_b)]


def to_cubic_bezier(
    points: Sequence[Sequence[float]],
    knots: Sequence[float],
    degree: int,
    weights: Sequence[float] | None = None,
) -> tuple[list[Point], list[float]]:
    """Cubic Bezier control points (3k+1, segments share end points) of a Maya NURBS curve, and for
    each control point its position along the curve as a fraction of the knot domain (0 at the
    first CV, 1 at the last). A quantity linear in those fractions (the strand taper) is linear
    along the curve. Returns ([], []) for a curve that has no span to draw."""
    n = len(points)
    if degree < 1 or n < degree + 1 or len(knots) != n + degree - 1:
        return [], []
    rational = weights is not None and any(abs(w - 1.0) > 1e-12 for w in weights)
    if rational:
        ctrl = [[p[0] * w, p[1] * w, p[2] * w, w] for p, w in zip(points, weights)]
    else:
        ctrl = [[float(p[0]), float(p[1]), float(p[2])] for p in points]
    t = [float(knots[0]), *map(float, knots), float(knots[-1])]
    lo, hi = t[degree], t[n]
    length = hi - lo
    if not length > 0.0:
        return [], []
    exact = degree <= 3 and not rational
    bounds = list(zip(*((p[0], p[1], p[2]) for p in points)))
    tol = max(TOLERANCE * sum((max(c) - min(c)) ** 2 for c in bounds) ** 0.5, 1e-12)

    def evaluate(span: int, u: float) -> tuple[list[float], list[float]]:
        value, deriv = _point_and_derivative(ctrl, t, span, degree, u)
        if not rational:
            return value, deriv
        w, dw = value[3], deriv[3]
        pos = [c / w for c in value[:3]]
        return pos, [(dc - p * dw) / w for dc, p in zip(deriv[:3], pos)]

    def hermite(span: int, u0: float, u1: float) -> tuple[list[float], ...]:
        h = (u1 - u0) / 3.0
        p0, d0 = evaluate(span, u0)
        p3, d3 = evaluate(span, u1)
        return p0, [p + h * d for p, d in zip(p0, d0)], [p - h * d for p, d in zip(p3, d3)], p3

    def deviation(segment, span: int, u0: float, u1: float) -> float:
        worst = 0.0
        for s in (0.25, 0.5, 0.75):
            m = 1.0 - s
            weights = (m * m * m, 3.0 * m * m * s, 3.0 * m * s * s, s * s * s)
            approx = [sum(w * cv[i] for w, cv in zip(weights, segment)) for i in range(3)]
            true = evaluate(span, u0 + (u1 - u0) * s)[0]
            worst = max(worst, sum((a - b) ** 2 for a, b in zip(approx, true)) ** 0.5)
        return worst

    out: list[Point] = []
    fractions: list[float] = []

    def emit(span: int, u0: float, u1: float, depth: int) -> None:
        segment = hermite(span, u0, u1)
        if not exact and depth < MAX_DEPTH and deviation(segment, span, u0, u1) > tol:
            mid = 0.5 * (u0 + u1)
            emit(span, u0, mid, depth + 1)
            emit(span, mid, u1, depth + 1)
            return
        for j, cv in enumerate(segment):
            if j == 0 and out:
                continue
            out.append((cv[0], cv[1], cv[2]))
            fractions.append((u0 + j * (u1 - u0) / 3.0 - lo) / length)

    for span in range(degree, n):
        a, b = t[span], t[span + 1]
        if b - a > length * 1e-12:
            emit(span, a, b, 0)
    return out, fractions


def sample_bezier(
    bezier: Sequence[Point], fractions: Sequence[float], per_segment: int = 12
) -> tuple[list[Point], list[float]]:
    """Points that lie on the cubic Bezier chain `bezier` (3k+1 points, as to_cubic_bezier returns),
    `per_segment` per segment plus the last end point, with each point's fraction along the curve.
    For renderers that draw a curve through its keys (Cycles) rather than from control points."""
    segments = (len(bezier) - 1) // 3
    if segments < 1 or per_segment < 1:
        return [], []
    out: list[Point] = []
    fracs: list[float] = []
    for k in range(segments):
        p0, p1, p2, p3 = bezier[3 * k:3 * k + 4]
        f0, f1 = fractions[3 * k], fractions[3 * k + 3]
        for j in range(per_segment + (1 if k == segments - 1 else 0)):
            s = j / per_segment
            m = 1.0 - s
            w = (m * m * m, 3.0 * m * m * s, 3.0 * m * s * s, s * s * s)
            out.append(tuple(sum(wi * cv[i] for wi, cv in zip(w, (p0, p1, p2, p3))) for i in range(3)))
            fracs.append(f0 + (f1 - f0) * s)
    return out, fracs
