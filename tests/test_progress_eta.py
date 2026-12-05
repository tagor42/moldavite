"""Unit tests for P4.2 Progress, ETA, and Finish/Failure Notifications (silica_progress.py)."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO_MAYA_SCRIPTS = Path(__file__).resolve().parent.parent / "maya_scripts"
if str(REPO_MAYA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(REPO_MAYA_SCRIPTS))

import silica_progress as prog


class ProgressEtaTests(unittest.TestCase):
    def test_format_duration(self):
        self.assertEqual(prog.format_duration(None), "--")
        self.assertEqual(prog.format_duration(0), "0s")
        self.assertEqual(prog.format_duration(45.2), "45s")
        self.assertEqual(prog.format_duration(135), "2m 15s")
        self.assertEqual(prog.format_duration(3840), "1h 04m")

    def test_tracker_computes_measured_eta_and_status_fields(self):
        tr = prog.ProgressTracker(10, start_time=100.0)
        self.assertIsNone(tr.avg_frame_sec)
        self.assertIsNone(tr.eta_sec)
        self.assertIn("ETA calculating", tr.status_line_text(current_frame=1))

        tr.record_frame(2.0)
        tr.record_frame(4.0)
        self.assertAlmostEqual(tr.avg_frame_sec, 3.0)
        self.assertAlmostEqual(tr.eta_sec, 24.0)  # 8 remaining * 3.0s
        line = tr.status_line_text(current_frame=2)
        self.assertIn("Frame 2", line)
        self.assertIn("2/10 (20%)", line)
        self.assertIn("3.0s/f", line)
        self.assertIn("ETA 24s", line)

        fields = tr.status_fields(last_image="/tmp/f.0002.png", last_exr="/tmp/f.0002.exr")
        self.assertEqual(fields["completed"], 2)
        self.assertEqual(fields["total"], 10)
        self.assertEqual(fields["eta_text"], "24s")
        self.assertEqual(fields["last_output_image"], "/tmp/f.0002.png")
        self.assertEqual(fields["last_output_exr"], "/tmp/f.0002.exr")

    def test_skipped_frames_do_not_skew_measured_average(self):
        tr = prog.ProgressTracker(5, start_time=0.0)
        tr.record_frame(None, skipped=True)
        self.assertIsNone(tr.avg_frame_sec)
        tr.record_frame(5.0)
        self.assertAlmostEqual(tr.avg_frame_sec, 5.0)
        self.assertAlmostEqual(tr.eta_sec, 15.0)

    def test_notification_respects_disable_env(self):
        sent = prog.send_macos_notification("Moldavite", "Done", env={"SILICA_DISABLE_NOTIFICATIONS": "1"})
        self.assertFalse(sent)

    def test_no_sys_path_mutation(self):
        src = (REPO_MAYA_SCRIPTS / "silica_progress.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("append", "insert"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "path":
                    self.fail("silica_progress.py must not mutate sys.path")


if __name__ == "__main__":
    unittest.main()
