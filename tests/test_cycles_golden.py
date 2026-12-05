"""Cover Cycles golden verification without starting Maya or a renderer."""

import argparse
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, call, patch

import verify_cycles_golden as golden


class CyclesGoldenTest(unittest.TestCase):
    def test_missing_arnold_baseline_or_cases_fails(self):
        args = argparse.Namespace(device="cpu", measure=None, kick="kick")
        with patch.object(golden.arnold_reference, "refresh_requested", return_value=False):
            with patch.object(golden.arnold_reference, "_read", return_value={}):
                with self.assertRaisesRegex(RuntimeError, "missing cases: lights, materials, silica_dome, textures"):
                    golden.arnold_baseline(args, "kick")
            partial = {golden.ARNOLD_TEST: {"cases": {"materials": {}, "textures": {}}}}
            with patch.object(golden.arnold_reference, "_read", return_value=partial):
                with self.assertRaisesRegex(RuntimeError, "missing cases: lights, silica_dome"):
                    golden.arnold_baseline(args, "kick")

    def test_arnold_refresh_and_skips_do_not_require_baselines(self):
        with (patch.object(golden.arnold_reference, "load") as load, redirect_stdout(StringIO()),
              patch.object(golden.arnold_reference, "refresh_requested", return_value=True)):
            for device, measure, kick in (("metal", None, "kick"), ("cpu", 2, "kick"), ("cpu", None, None)):
                with self.subTest(device=device, measure=measure, kick=kick):
                    args = argparse.Namespace(device=device, measure=measure, kick="kick")
                    self.assertEqual(golden.arnold_baseline(args, kick), (False, {}))
            refresh_args = argparse.Namespace(device="cpu", measure=None, kick="kick")
            self.assertEqual(golden.arnold_baseline(refresh_args, "kick"), (True, {}))
        load.assert_not_called()

    def test_mtoa_load_failure_stops_verification(self):
        maya = ModuleType("maya")
        maya.standalone = Mock()
        maya.cmds = Mock()
        maya.cmds.loadPlugin.side_effect = [None, RuntimeError("could not load plugin")]
        modules = {"maya": maya, "maya.standalone": maya.standalone, "silica_maya": Mock()}
        with (patch.dict(sys.modules, modules), patch.dict(os.environ),
              patch.object(sys, "argv", [golden.__file__]), patch.object(golden, "verify") as verify):
            with self.assertRaisesRegex(RuntimeError, "require MtoA.*aiExposure and aiNormalize"):
                golden.main()
        verify.assert_not_called()
        maya.standalone.uninitialize.assert_called_once()

    def test_mean_channels_and_grid_share_inclusive_tolerance(self):
        actual = {"mean_rgb": [1.1, 0.8, 0.1], "luminance_grid": [[0.9, 1.2, 0.0]]}
        baseline = {"mean_rgb": [1.0, 1.0, 0.0], "luminance_grid": [[1.0, 1.0, 0.0]]}
        with patch.dict(golden.LOOK_TOLERANCES, {"lights": 0.1}), redirect_stdout(StringIO()):
            failures = golden.report_look("lights", actual, baseline)
        self.assertEqual(len(failures), 3)
        self.assertIn("mean G ratio 0.8", failures[0])
        self.assertIn("mean B ratio inf", failures[1])
        self.assertIn("luminance (0, 1) 1.2", failures[2])

    def test_arnold_depths_use_effective_cycles_limits(self):
        settings = {"max_diffuse_depth": 3, "max_glossy_depth": 7, "max_mirror_depth": 5, "max_depth": 6,
                    "sample_clamping": False, "adaptive": False, "max_volume_depth": 2}
        silica = Mock()
        silica.read_render_settings.return_value = settings
        self.assertEqual(golden.arnold_depths(silica),
                         {"diffuse_depth": 3, "specular_depth": 7, "transmission_depth": 7, "total_depth": 7})
        settings.update(enable_gi=False, enable_reflections=False)
        self.assertEqual(golden.arnold_depths(silica),
                         {"diffuse_depth": 0, "specular_depth": 0, "transmission_depth": 5, "total_depth": 6})
        settings.update(shading_mode="direct_only")
        self.assertEqual(golden.arnold_depths(silica),
                         {"diffuse_depth": 0, "specular_depth": 0, "transmission_depth": 0, "total_depth": 0})

    def test_render_ass_sets_only_requested_depths_before_export(self):
        mtoa = ModuleType("mtoa")
        mtoa.core = Mock()
        options = "defaultArnoldRenderOptions"
        cases = (
            ({"diffuse_depth": 0}, [call(f"{options}.GIDiffuseDepth", 0)]),
            ({"diffuse_depth": 3, "specular_depth": 4, "transmission_depth": 6, "total_depth": 6},
             [call(f"{options}.{attr}", depth) for attr, depth in
              (("GIDiffuseDepth", 3), ("GISpecularDepth", 4), ("GITransmissionDepth", 6), ("GITotalDepth", 6))]),
        )
        with (TemporaryDirectory() as temp, patch.dict(sys.modules, {"mtoa": mtoa, "mtoa.core": mtoa.core}),
              patch.object(golden.arnold_reference, "run_kick") as kick):
            for kwargs, expected in cases:
                with self.subTest(depths=kwargs):
                    cmds = Mock()
                    cmds.getAttr.return_value = False  # auto-tx reads back off (disable_autotx)
                    # The rendering space reads back as the reference's (use_reference_rendering_space).
                    cmds.colorManagementPrefs.return_value = golden.arnold_reference.REFERENCE_RENDERING_SPACE

                    def export(**options):
                        calls = [entry for entry in cmds.setAttr.call_args_list if "RenderOptions.GI" in entry.args[0]]
                        self.assertEqual(calls, expected)
                        Path(options["f"]).write_text("options {}\n")

                    cmds.arnoldExportAss.side_effect = export
                    golden.arnold_reference.export_and_render_ass(cmds, "cameraShape", Path(temp), width=160, height=90,
                                                       aa=golden.ARNOLD_AA, kick="kick", **kwargs)
                    command = kick.call_args.args[0]
                    self.assertEqual(command[command.index("-as") + 1], "8")

    def test_measurement_destinations_and_repository_guard(self):
        parser = argparse.ArgumentParser()
        with TemporaryDirectory() as temp:
            scratch = Path(temp).resolve()
            repo = scratch / "repo"
            repo.mkdir()
            alias = scratch / "alias"
            alias.symlink_to(repo, target_is_directory=True)
            with patch.object(golden, "REPO", repo):
                for flag in ("out", "keep"):
                    args = argparse.Namespace(out=None, keep=None)
                    setattr(args, flag, alias / "new")
                    with self.subTest(flag=flag), redirect_stderr(StringIO()) as stderr:
                        with self.assertRaises(SystemExit):
                            golden.measurement_output(args, parser)
                        self.assertIn(f"--{flag} must point outside the repository", stderr.getvalue())
                default = golden.measurement_output(argparse.Namespace(out=None, keep=None), parser)
                self.assertEqual(default.parent, Path("/tmp"))
                self.assertRegex(default.name, r"^silica-cycles-golden-measure-\d{8}T\d{12}Z\.json$")
                kept = golden.measurement_output(argparse.Namespace(out=None, keep=scratch), parser)
                self.assertEqual(kept.parent, scratch)
                explicit = golden.measurement_output(argparse.Namespace(out=scratch, keep=None), parser)
                self.assertEqual(explicit, scratch / "cycles-golden-measure.json")

    def test_measurement_copies_report_from_run_root(self):
        args = argparse.Namespace(device="cpu", measure=2, kick="kick")
        measurement = {"seconds": [1.0, 1.1]}
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            output = Path(temp) / "retained" / "report.json"
            with (patch.object(golden, "CYCLES_SCENES", {"materials": None}),
                  patch.object(golden, "build_scene"), patch.object(golden.shutil, "which", return_value=None),
                  patch.object(golden, "measure_scene", return_value=measurement), redirect_stdout(StringIO()) as log):
                golden.verify(Mock(), Mock(), root, args, measure_output=output)
            report = output.read_text()
            self.assertEqual(report, (root / "cycles-golden-measure.json").read_text())
            self.assertEqual(json.loads(report)["scenes"], {"materials": measurement})
            self.assertIn(f"Wrote {output}", log.getvalue())
