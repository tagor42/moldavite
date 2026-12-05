"""Check the frozen exposure offsets used by the golden scenes and migration."""

import math
import sys
import unittest
from pathlib import Path

import golden_scenes

MAYA_SCRIPTS = Path(__file__).resolve().parents[1] / "maya_scripts"
sys.path.insert(0, str(MAYA_SCRIPTS))

import arnold_lights


class GoldenScenesTest(unittest.TestCase):
    def test_legacy_exposures_match_shared_offsets(self):
        self.assertEqual(golden_scenes.LEGACY_EXPOSURE, arnold_lights.LEGACY_EXPOSURE)

    def test_legacy_exposure_factors(self):
        # The old exporter's constant per light type (apply_scene_scale: scene_scale 0.01 and pi).
        legacy = arnold_lights.LEGACY_EXPOSURE
        self.assertAlmostEqual(2 ** legacy["areaLight"], 1e4 * 0.25 / math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["aiAreaLight"], 1e4 * 0.25 / math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["areaLight_quadratic"], 1e4 / (4 * math.pi ** 2), places=6)
        self.assertAlmostEqual(2 ** legacy["pointLight"], 1e4 / (4 * math.pi), places=6)
        self.assertAlmostEqual(2 ** legacy["spotLight"], 1e4 / math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["directionalLight"], math.pi, places=6)
        self.assertAlmostEqual(2 ** legacy["meshLight"], 1e4 / math.pi, places=6)
