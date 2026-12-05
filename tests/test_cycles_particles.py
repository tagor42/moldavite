"""Pure-Python unit tests for Maya nParticle / particle translation (cycles_particles & particleSamplerInfo)."""

import math
import unittest

import cycles_graph as graph
import cycles_particles as cp


class CyclesParticlesUnitTest(unittest.TestCase):
    def test_effective_radii_multiplier_and_clamps(self):
        self.assertEqual(cp.effective_radii(0), [])
        r = cp.effective_radii(3, radius_pp=[0.1, 0.5, 2.0], multiplier=2.0, min_radius=0.3, max_radius=1.5)
        self.assertEqual(r, [0.3, 1.0, 1.5])
        r_scalar = cp.effective_radii(2, radius_pp=None, scalar_radius=0.25, multiplier=0.5)
        self.assertEqual(r_scalar, [0.125, 0.125])

    def test_expand_multipoints_deterministic_and_bounded(self):
        pos = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)]
        rad = [0.1, 0.2]
        col = [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        opa = [1.0, 0.5]
        ids = [10.0, 20.0]
        p1, r1, c1, o1, i1, _ = cp.expand_multipoints(pos, rad, col, opa, ids, multi_count=4, multi_radius=0.5)
        p2, _, _, _, _, _ = cp.expand_multipoints(pos, rad, col, opa, ids, multi_count=4, multi_radius=0.5)
        self.assertEqual(len(p1), 8)
        self.assertEqual(p1, p2)  # deterministic
        self.assertEqual(p1[0], (0.0, 0.0, 0.0))
        self.assertEqual(p1[4], (5.0, 0.0, 0.0))
        for pt in p1[:4]:
            self.assertLessEqual(math.dist(pt, (0.0, 0.0, 0.0)), 0.5 + 1e-6)
        self.assertEqual(c1[:4], [(1.0, 0.0, 0.0)] * 4)
        self.assertEqual(o1[4:], [0.5] * 4)
        self.assertEqual(r1[4:], [0.2] * 4)
        self.assertEqual(i1[:4], [10.0] * 4)

    def test_build_streak_curves_and_tube_taper(self):
        pos = [(1.0, 2.0, 3.0)]
        vel = [(24.0, 0.0, 0.0)]
        rad = [0.1]
        col = [(0.9, 0.2, 0.1)]
        opa = [0.8]
        counts, pts, widths, vcols, vopas = cp.build_streak_curves(
            pos, vel, rad, col, opa, tail_size=2.0, fps=24.0, radius0=0.05, radius1=0.2,
        )
        self.assertEqual(counts, [2])
        self.assertEqual(pts[0], (-1.0, 2.0, 3.0))  # P - vel * (2/24) = (1-2, 2, 3)
        self.assertEqual(pts[1], (1.0, 2.0, 3.0))
        self.assertAlmostEqual(widths[0], 0.4)  # 2 * radius1 (tail)
        self.assertAlmostEqual(widths[1], 0.1)  # 2 * radius0 (head)
        self.assertEqual(vcols, [(0.9, 0.2, 0.1), (0.9, 0.2, 0.1)])
        self.assertEqual(vopas, [0.8, 0.8])

    def test_build_sprite_quads_camera_facing_and_twist(self):
        pos = [(0.0, 1.0, 0.0)]
        pts, fvc, fvi, uvs, vcols, vopas = cp.build_sprite_quads(
            pos, [2.0], [1.0], [0.0], [(0.2, 0.8, 0.3)], [0.75],
            cam_right=(1.0, 0.0, 0.0), cam_up=(0.0, 1.0, 0.0),
        )
        self.assertEqual(fvc, [4])
        self.assertEqual(fvi, [0, 1, 2, 3])
        self.assertEqual(pts[0], (-1.0, 0.5, 0.0))
        self.assertEqual(pts[2], (1.0, 1.5, 0.0))
        self.assertEqual(len(uvs), 4)
        self.assertEqual(len(vcols), 4)
        self.assertEqual(len(vopas), 4)

    def test_particle_sampler_info_registered_in_cycles_graph(self):
        self.assertIn("particleSamplerInfo", graph.HANDLERS)


if __name__ == "__main__":
    unittest.main()
