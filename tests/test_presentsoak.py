"""Pure helpers of the presentsoak GUI step (tests/gui_cycles_viewport.py step_presentsoak, Track R2):
image validity, port-size comparison, teardown line parsing and the check evaluation."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import analyze_cycles_viewport as an  # noqa: E402

LINE = "[silica_metal_present] frames=210 dropped=0 gpu_errors=0 blit_fail=0 max_blit_gpu_ms=1.653"


def good_event(i=0, **over):
    event = {"i": i, "kind": "layout:four_view", "valid": True, "valid_reason": "", "still_mae": 0.001,
             "port": [3630, 1398], "fw": 3630, "fh": 1398, "present": "metal", "size_ok": True}
    event.update(over)
    return event


def good_record(**over):
    record = {"duration_s": 900, "ran_s": 905, "resize_sec": 20, "metal_present_requested": True,
              "events": [good_event(i) for i in range(44)], "present_counts": {"metal": 5000},
              "teardown": {"drivers": 1, "frames": 210, "dropped": 0, "gpu_errors": 0, "blit_fail": 0,
                           "max_blit_gpu_ms": 1.6},
              "new_errors": 0}
    record.update(over)
    return record


class ImageValidity(unittest.TestCase):
    def test_noise_image_is_valid(self):
        rng = np.random.default_rng(1)
        self.assertEqual(an.soak_image_valid(rng.random((8, 8, 3))), (True, ""))

    def test_nan_black_and_uniform_fail(self):
        img = np.random.default_rng(2).random((8, 8, 3))
        bad = img.copy()
        bad[0, 0, 0] = np.nan
        self.assertFalse(an.soak_image_valid(bad)[0])
        self.assertIn("zero", an.soak_image_valid(np.zeros((4, 4, 3)))[1])
        self.assertIn("uniform", an.soak_image_valid(np.full((4, 4, 3), 0.5))[1])
        self.assertFalse(an.soak_image_valid(np.zeros((0, 3)))[0])


class SizeMatch(unittest.TestCase):
    def test_equal_and_two_pixel_tolerance(self):
        self.assertTrue(an.soak_size_matches(3630, 1398, 3630, 1398))
        self.assertTrue(an.soak_size_matches(3630, 1396, 3630, 1398))  # MtoA passes: 2 px less
        self.assertFalse(an.soak_size_matches(3630, 1394, 3630, 1398))
        self.assertFalse(an.soak_size_matches(1815, 699, 3630, 1398))  # a stale size after a resize

    def test_ratio_and_missing(self):
        self.assertTrue(an.soak_size_matches(1815, 699, 3630, 1398, ratio=0.5))
        self.assertFalse(an.soak_size_matches(None, 1398, 3630, 1398))


class TeardownLines(unittest.TestCase):
    def test_parse_and_sum(self):
        text = f"junk\n{LINE}\nmore\n[silica_metal_present] frames=10 dropped=2 gpu_errors=1 blit_fail=3 max_blit_gpu_ms=4.5\n"
        rows = an.parse_metal_present_lines(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {"frames": 210, "dropped": 0, "gpu_errors": 0, "blit_fail": 0,
                                   "max_blit_gpu_ms": 1.653})
        total = an.summarise_metal_present(rows)
        self.assertEqual((total["drivers"], total["frames"], total["dropped"], total["gpu_errors"],
                          total["blit_fail"], total["max_blit_gpu_ms"]), (2, 220, 2, 1, 3, 4.5))

    def test_none_without_line(self):
        self.assertEqual(an.parse_metal_present_lines("[silica_metal_present] no free slot"), [])
        self.assertIsNone(an.summarise_metal_present([]))
        self.assertEqual(an.parse_metal_present_lines(None), [])


class Checks(unittest.TestCase):
    def test_all_true_and_never_none(self):
        checks = an.evaluate_present_soak_checks(good_record())
        self.assertEqual(len(checks), 8)
        self.assertTrue(all(v is True for v in checks.values()), checks)
        self.assertEqual(an.present_soak_check_reasons(good_record()), {})

    def test_empty_record_is_all_false_not_none(self):
        checks = an.evaluate_present_soak_checks({})
        self.assertTrue(all(isinstance(v, bool) for v in checks.values()))
        self.assertFalse(checks["soak_full_duration"])
        self.assertFalse(checks["resize_events_ran"])
        self.assertFalse(checks["frames_valid"])
        self.assertFalse(checks["present_as_requested"])
        self.assertTrue(checks["no_new_errors"])

    def test_duration(self):
        self.assertFalse(an.evaluate_present_soak_checks(good_record(ran_s=800))["soak_full_duration"])
        self.assertTrue(an.evaluate_present_soak_checks(good_record(ran_s=855))["soak_full_duration"])

    def test_event_count(self):
        few = good_record(events=[good_event(i) for i in range(43)])
        self.assertFalse(an.evaluate_present_soak_checks(few)["resize_events_ran"])
        self.assertIn("need >= 44", an.present_soak_check_reasons(few)["resize_events_ran"])

    def test_per_event_failures(self):
        events = [good_event(i) for i in range(44)]
        events[3] = good_event(3, valid=False, valid_reason="uniform image")
        events[4] = good_event(4, size_ok=False, fw=1815)
        events[5] = good_event(5, still_mae=0.02)
        events[6] = good_event(6, still_mae=None)
        checks = an.evaluate_present_soak_checks(good_record(events=events))
        self.assertFalse(checks["frames_valid"])
        self.assertFalse(checks["sizes_follow_panel"])
        self.assertFalse(checks["still_image_stable"])
        self.assertIn("mae None", an.present_soak_check_reasons(good_record(events=events))["still_image_stable"])

    def test_present_as_requested(self):
        self.assertFalse(an.evaluate_present_soak_checks(good_record(present_counts={"metal": 10, "cpu": 1}))
                         ["present_as_requested"])
        self.assertFalse(an.evaluate_present_soak_checks(good_record(present_counts={}))["present_as_requested"])
        self.assertFalse(an.evaluate_present_soak_checks(good_record(present_counts={"metal": 10, "missing": 1}))
                         ["present_as_requested"])
        control = good_record(metal_present_requested=False, present_counts={"cpu": 99}, teardown=None)
        checks = an.evaluate_present_soak_checks(control)
        self.assertTrue(checks["present_as_requested"])
        self.assertTrue(checks["no_gpu_errors"])  # CPU control: no teardown line expected

    def test_gpu_errors(self):
        self.assertFalse(an.evaluate_present_soak_checks(good_record(teardown=None))["no_gpu_errors"])
        bad = good_record(teardown={"gpu_errors": 1, "blit_fail": 0})
        self.assertFalse(an.evaluate_present_soak_checks(bad)["no_gpu_errors"])
        bad = good_record(teardown={"gpu_errors": 0, "blit_fail": 2})
        self.assertFalse(an.evaluate_present_soak_checks(bad)["no_gpu_errors"])

    def test_new_errors(self):
        self.assertFalse(an.evaluate_present_soak_checks(good_record(new_errors=1))["no_new_errors"])


if __name__ == "__main__":
    unittest.main()
