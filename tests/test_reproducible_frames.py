"""Unit tests for P1.5 Reproducible Frames (silica_repro.py)."""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_MAYA_SCRIPTS = Path(__file__).resolve().parent.parent / "maya_scripts"
if str(REPO_MAYA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(REPO_MAYA_SCRIPTS))

import cycles_render
import silica_pipeline as pipeline
import silica_repro as repro


class ReproducibleFramesTests(unittest.TestCase):
    def test_settings_hash_deterministic_and_ignores_output_paths(self):
        cfg1 = {"width": 1920, "height": 1080, "spp": 16, "max_depth": 6, "output_dir": "/tmp/a"}
        cfg2 = {"width": 1920, "height": 1080, "spp": 16, "max_depth": 6, "output_dir": "/tmp/b"}
        cfg3 = {"width": 1920, "height": 1080, "spp": 36, "max_depth": 6, "output_dir": "/tmp/a"}
        self.assertEqual(repro.compute_settings_hash(cfg1), repro.compute_settings_hash(cfg2))
        self.assertNotEqual(repro.compute_settings_hash(cfg1), repro.compute_settings_hash(cfg3))

    def test_effective_frame_seed_matches_cycles_driver_command(self):
        expected = (10 + 5 * 0x9E3779B1) & 0x7FFFFFFF
        self.assertEqual(repro.effective_frame_seed(10, 5, lock_sampling_pattern=False), expected)
        self.assertEqual(repro.effective_frame_seed(10, 5, lock_sampling_pattern=True), 10)
        self.assertEqual(repro.effective_frame_seed(10, None, lock_sampling_pattern=False), 10)

        install = cycles_render.CyclesInstall.at("/tmp/fake_cycles")
        cfg = {
            "max_depth": 4, "max_diffuse_depth": 2, "max_glossy_depth": 2, "max_mirror_depth": 2,
            "adaptive": False, "adaptive_error": 0.03, "sample_clamping": False, "sample_clamping_value": 10.0,
            "transparent_background": False, "sampling_seed": 10, "lock_sampling_pattern": False,
        }
        frame = {"exr": "b.exr", "aov_paths": {}, "light_group_paths": {}, "width": 64, "height": 64, "spp": 4}
        cmd = cycles_render.driver_command(install, Path("s.usd"), frame, cfg, "/Cam", sequence_frame=5)
        seed_idx = cmd.index("--seed") + 1
        self.assertEqual(int(cmd[seed_idx]), expected)

    def test_stamp_and_read_real_multilayer_exr_preserves_channels_alpha_compression_and_parts(self):
        # Same lookup as the plug-in (silica_maya._find_tool -> pipeline.find_tool): PATH, then
        # <SILICA_CYCLES_DIR>/install-maya/bin/oiiotool, then the MtoA copy.
        oiiotool = pipeline.find_tool("oiiotool")
        self.assertIsNotNone(oiiotool, "oiiotool not found the way the plug-in finds it")
        with tempfile.TemporaryDirectory() as td:
            part0 = Path(td) / "beauty.exr"
            part1 = Path(td) / "albedo.exr"
            multi = Path(td) / "frame.0003.exr"
            subprocess.run(
                [oiiotool, "--pattern", "fill:top=0.1,0.2,0.3,0.4:bottom=0.8,0.6,0.5,0.9",
                 "16x16", "4", "-d", "half", "--compression", "zip", "-o", str(part0)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                [oiiotool, "--pattern", "fill:left=0.9,0.1,0.2:right=0.2,0.8,0.4",
                 "16x16", "3", "-d", "half", "--compression", "zip", "-o", str(part1)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                [oiiotool, str(part0), str(part1), "--siappend", "--compression", "zip", "-o", str(multi)],
                check=True, capture_output=True, text=True,
            )
            backup = Path(td) / "before.exr"
            shutil.copy2(multi, backup)

            before_struct = repro._exr_structure(backup, oiiotool)
            self.assertEqual(len(before_struct), 2)
            self.assertIn("A", before_struct[0]["channels"])
            self.assertEqual(before_struct[0]["compression"], "zip")

            cfg = {"width": 16, "height": 16, "spp": 9, "sampling_seed": 7, "lock_sampling_pattern": False}
            meta = repro.build_exr_metadata(cfg, frame=3, device="METAL")
            ok = repro.stamp_exr_metadata(multi, meta, oiiotool)
            self.assertTrue(ok)

            after_struct = repro._exr_structure(multi, oiiotool)
            self.assertEqual(after_struct, before_struct)

            # Verify pixel equality across both parts (including alpha on part 0)
            diff = subprocess.run(
                [oiiotool, "-a", str(backup), str(multi), "--diff", "--fail", "0", "--hardfail", "0",
                 "--failpercent", "0"],
                capture_output=True, text=True,
            )
            self.assertEqual(diff.returncode, 0, diff.stdout + diff.stderr)

            got = repro.read_exr_metadata(multi, oiiotool)
            expected_seed = str((7 + 3 * 0x9E3779B1) & 0x7FFFFFFF)
            self.assertEqual(got["silica:seed"], expected_seed)
            self.assertEqual(got["silica:seed_policy"], "per_frame")
            self.assertEqual(got["silica:device"], "METAL")
            self.assertEqual(got["silica:frame"], "3")

    def test_stamp_refuses_to_replace_file_when_pixels_differ(self):
        oiiotool = pipeline.find_tool("oiiotool")
        self.assertIsNotNone(oiiotool)
        with tempfile.TemporaryDirectory() as td:
            a, b, c = (Path(td) / n for n in ("a.exr", "b.exr", "c.exr"))
            base = [oiiotool, "--pattern", "fill:left=0.9,0.1,0.2:right=0.2,0.8,0.4", "16x16", "3", "-d", "half"]
            subprocess.run([*base, "-o", str(a)], check=True, capture_output=True)
            subprocess.run([*base, "-o", str(b)], check=True, capture_output=True)
            subprocess.run([oiiotool, "--pattern", "fill:left=0.9,0.1,0.2:right=0.2,0.8,0.5", "16x16", "3",
                            "-d", "half", "-o", str(c)], check=True, capture_output=True)
            self.assertTrue(repro._pixels_identical(a, b, oiiotool))
            self.assertFalse(repro._pixels_identical(a, c, oiiotool))
            # A stamp whose re-encode changed pixels must leave the original untouched.
            original = a.read_bytes()
            real_run = subprocess.run

            def fake_run(cmd, *args, **kwargs):
                if "--sattrib" in cmd:
                    out = Path(cmd[cmd.index("-o") + 1])
                    out.write_bytes(c.read_bytes())
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return real_run(cmd, *args, **kwargs)

            from unittest import mock
            with mock.patch.object(repro.subprocess, "run", side_effect=fake_run):
                self.assertFalse(repro.stamp_exr_metadata(a, {"silica:seed": "1"}, oiiotool))
            self.assertEqual(a.read_bytes(), original)
            self.assertFalse(list(Path(td).glob(".*.meta.exr")))

    def test_non_exr_dummy_file_is_not_corrupted(self):
        with tempfile.TemporaryDirectory() as td:
            dummy = Path(td) / "stub.exr"
            dummy.write_bytes(b"NOT_AN_EXR")
            ok = repro.stamp_exr_metadata(dummy, {"silica:seed": "0"}, "oiiotool")
            self.assertFalse(ok)
            self.assertEqual(dummy.read_bytes(), b"NOT_AN_EXR")

    def test_no_sys_path_mutation(self):
        src = (REPO_MAYA_SCRIPTS / "silica_repro.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("append", "insert"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "path":
                    self.fail("silica_repro.py must not mutate sys.path")


if __name__ == "__main__":
    unittest.main()
