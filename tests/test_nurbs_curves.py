"""Unit tests for maya_scripts/nurbs_curves.py (Maya NURBS spans in cubic Bezier form).

Every Bezier segment is checked against an independent Cox-de Boor evaluation of the NURBS curve.
The knot vectors below are what MFnNurbsCurve.knots() returns for the same curves in Maya 2027.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))

import nurbs_curves as nc  # noqa: E402

# cmds.curve(degree=3, point=...) from tests/golden_scenes.py (one clamped span).
STRAND = [(0.0, -1.0, 1.5), (0.1, -0.3, 1.5), (-0.1, 0.3, 1.6), (0.0, 0.9, 1.7)]
# cmds.circle(): periodic degree 3, 8 spans, 11 CVs (the last 3 repeat the first 3).
_C, _S = 0.783612, 1.108194
CIRCLE_CVS = [(_C, _C, 0), (0, _S, 0), (-_C, _C, 0), (-_S, 0, 0), (-_C, -_C, 0), (0, -_S, 0), (_C, -_C, 0), (_S, 0, 0)]
CIRCLE_CVS += CIRCLE_CVS[:3]
CIRCLE_KNOTS = [float(k) for k in range(-2, 11)]
# cmds.curve(ep=[(0,0,0), (1,2,0), (4,0,0), (5,3,0)]): chord-length knots.
EP_CVS = [(0, 0, 0), (0.252, 0.954, 0), (0.911, 3.447, 0), (4.488, -1.784, 0), (4.837, 1.477, 0), (5, 3, 0)]
EP_KNOTS = [0.0, 0.0, 0.0, 2.23606797749979, 5.841619252963779, 9.00389691313216, 9.00389691313216, 9.00389691313216]


def _basis(t, i, p, u):
    if p == 0:
        return 1.0 if t[i] <= u < t[i + 1] else 0.0
    left = 0.0 if t[i + p] == t[i] else (u - t[i]) / (t[i + p] - t[i]) * _basis(t, i, p - 1, u)
    right = 0.0 if t[i + p + 1] == t[i + 1] else (t[i + p + 1] - u) / (t[i + p + 1] - t[i + 1]) * _basis(t, i + 1, p - 1, u)
    return left + right


def reference_point(points, maya_knots, degree, u, weights=None):
    """NURBS point by Cox-de Boor on the textbook knot vector (Maya's plus one knot at each end)."""
    t = [maya_knots[0], *maya_knots, maya_knots[-1]]
    weights = weights or [1.0] * len(points)
    num, den = [0.0, 0.0, 0.0], 0.0
    for i, (p, w) in enumerate(zip(points, weights)):
        b = _basis(t, i, degree, u) * w
        den += b
        num = [n + b * c for n, c in zip(num, p)]
    return [n / den for n in num]


def bezier_point(segment, s):
    m = 1.0 - s
    return [m ** 3 * a + 3 * m * m * s * b + 3 * m * s * s * c + s ** 3 * d for a, b, c, d in zip(*segment)]


def max_error(points, knots, degree, weights=None):
    bez, fractions = nc.to_cubic_bezier(points, knots, degree, weights)
    lo, hi = knots[degree - 1], knots[len(points) - 1]
    worst = 0.0
    for k in range((len(bez) - 1) // 3):
        segment = bez[3 * k:3 * k + 4]
        u0, u1 = (lo + fractions[3 * k + j] * (hi - lo) for j in (0, 3))
        for s in (0.05 * i for i in range(1, 20)):  # interior: Cox-de Boor is ambiguous on knots
            ref = reference_point(points, knots, degree, u0 + (u1 - u0) * s, weights)
            worst = max(worst, max(abs(a - b) for a, b in zip(bezier_point(segment, s), ref)))
    return worst, bez, fractions


class CubicBezierTest(unittest.TestCase):
    def assertPointEqual(self, a, b, places=9):
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=places)

    def test_clamped_single_span_is_its_own_bezier(self):
        # Maya's default curve runs through its end CVs; a uniform B-spline of the same CVs did not.
        bez, fractions = nc.to_cubic_bezier(STRAND, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3)
        self.assertEqual(len(bez), 4)
        for a, b in zip(bez, STRAND):
            self.assertPointEqual(a, b)
        for f, e in zip(fractions, (0.0, 1 / 3, 2 / 3, 1.0)):
            self.assertAlmostEqual(f, e)

    def test_multi_span_clamped_curve(self):
        points = [(0, 0, 0), (1, 1, 0), (2, 0, 0), (3, 1, 0), (4, 0, 0), (5, 1, 0)]
        worst, bez, fractions = max_error(points, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0], 3)
        self.assertLess(worst, 1e-12)
        self.assertEqual(len(bez), 3 * 3 + 1)
        self.assertPointEqual(bez[0], points[0])
        self.assertPointEqual(bez[-1], points[-1])
        self.assertEqual(fractions, sorted(fractions))

    def test_non_uniform_ep_curve(self):
        worst, bez, _ = max_error(EP_CVS, EP_KNOTS, 3)
        self.assertLess(worst, 1e-12)
        self.assertPointEqual(bez[0], EP_CVS[0])
        self.assertPointEqual(bez[-1], EP_CVS[-1])

    def test_periodic_circle_closes(self):
        worst, bez, fractions = max_error(CIRCLE_CVS, CIRCLE_KNOTS, 3)
        self.assertLess(worst, 1e-12)
        self.assertEqual(len(bez), 8 * 3 + 1)
        self.assertPointEqual(bez[0], bez[-1])
        self.assertAlmostEqual(fractions[0], 0.0)
        self.assertAlmostEqual(fractions[-1], 1.0)

    def test_triple_interior_knot_keeps_the_kink(self):
        points = [(0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 1, 0), (4, 0, 0), (5, 1, 2), (6, 0, 0)]
        worst, bez, _ = max_error(points, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0], 3)
        self.assertLess(worst, 1e-12)
        self.assertEqual(len(bez), 7)
        self.assertPointEqual(bez[3], points[3])  # the curve passes through the CV at the kink

    def test_linear_and_quadratic_are_exact(self):
        line = [(0, 0, 0), (1, 1, 0), (2, 0, 0)]
        worst, bez, _ = max_error(line, [0.0, 1.0, 2.0], 1)
        self.assertLess(worst, 1e-12)
        self.assertEqual(len(bez), 7)
        self.assertPointEqual(bez[3], line[1])
        self.assertPointEqual(bez[1], (1 / 3, 1 / 3, 0))
        worst, bez, _ = max_error([(0, 0, 0), (1, 1, 0), (2, 0, 0), (3, 2, 0)], [0.0, 0.0, 1.0, 2.0, 2.0], 2)
        self.assertLess(worst, 1e-12)
        self.assertEqual(len(bez), 7)

    def test_degree_five_and_rational_are_approximated_within_tolerance(self):
        zigzag = [(float(i), float(i % 2), 0.0) for i in range(8)]
        worst, bez, _ = max_error(zigzag, [0.0] * 5 + [1.0, 2.0] + [3.0] * 5, 5)
        self.assertLess(worst, 5 * nc.TOLERANCE * 7.1)
        self.assertGreater(len(bez), 3 * 3 + 1)  # spans were split
        self.assertPointEqual(bez[0], zigzag[0])
        self.assertPointEqual(bez[-1], zigzag[-1])
        points = [(0, 0, 0), (1, 2, 0), (3, 2, 0), (4, 0, 0), (5, 1, 1)]
        weights = [1.0, 2.0, 0.5, 1.0, 1.5]
        worst, bez, _ = max_error(points, [0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0], 3, weights)
        self.assertLess(worst, 5 * nc.TOLERANCE * 5.2)
        self.assertPointEqual(bez[-1], points[-1])

    def test_fractions_make_the_taper_linear(self):
        # A linear radius r(f) put on the Bezier points is the same linear function along the curve.
        bez, fractions = nc.to_cubic_bezier(EP_CVS, EP_KNOTS, 3)
        self.assertEqual(len(bez), len(fractions))
        for k in range(0, len(fractions) - 1, 3):
            f0, f3 = fractions[k], fractions[k + 3]
            for j in (1, 2):
                self.assertAlmostEqual(fractions[k + j], f0 + (f3 - f0) * j / 3)

    def test_sample_bezier_lies_on_the_curve_with_linear_fractions(self):
        bez, fractions = nc.to_cubic_bezier(EP_CVS, EP_KNOTS, 3)
        pts, fracs = nc.sample_bezier(bez, fractions, 8)
        segments = (len(bez) - 1) // 3
        self.assertEqual(len(pts), 8 * segments + 1)
        self.assertPointEqual(pts[0], bez[0])
        self.assertPointEqual(pts[-1], bez[-1])
        self.assertAlmostEqual(fracs[0], 0.0)
        self.assertAlmostEqual(fracs[-1], 1.0)
        self.assertEqual(fracs, sorted(fracs))
        self.assertPointEqual(pts[8], bez[3])  # segment joints are sample points
        self.assertEqual(nc.sample_bezier([], [], 8), ([], []))

    def test_invalid_input_draws_nothing(self):
        self.assertEqual(nc.to_cubic_bezier(STRAND, [0.0, 1.0], 3), ([], []))
        self.assertEqual(nc.to_cubic_bezier(STRAND[:3], [0.0, 0.0, 1.0, 1.0], 3), ([], []))
        self.assertEqual(nc.to_cubic_bezier(STRAND, [0.0] * 6, 3), ([], []))


if __name__ == "__main__":
    unittest.main()
