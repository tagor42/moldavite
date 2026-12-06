"""Pure-Python tests for Arnold reference storage and the kick log check."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import arnold_reference as ref


class ArnoldReferenceTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "arnold_reference.json"
        reference_path = patch.object(ref, "REFERENCE_PATH", self.path)
        reference_path.start()
        self.addCleanup(reference_path.stop)
        pause = patch.object(ref, "LICENCE_RETRY_PAUSE_SEC", 0.0)
        pause.start()
        self.addCleanup(pause.stop)

    def run_with_log(self, message, returncode=0):
        cmd = ["kick", "-i", "scene.ass"]
        log_path = self.root / "kick.log"

        def fake_run(args, *, stdout, stderr, cwd, env):
            self.assertEqual(args, cmd)
            self.assertEqual(env["ARNOLD_ADP_DISABLE"], "1")
            self.assertEqual(Path(stdout.name), log_path)
            self.assertEqual(stderr, subprocess.STDOUT)
            self.assertEqual(cwd, self.root)
            stdout.write(message + "\n")
            return subprocess.CompletedProcess(args, returncode)

        with patch.object(ref.subprocess, "run", side_effect=fake_run):
            ref.run_kick(cmd, log_path, self.root)

    def test_accepts_normal_authorization(self):
        message = "authorizing with default license managers\nskip_license_check false\nrender done"
        self.run_with_log(message)
        self.assertEqual((self.root / "kick.log").read_text(), message + "\n")

    def test_rejects_watermarks_and_licence_failures_even_on_zero_exit(self):
        for message in ("WARNING | rendering with Watermarks", "skip_license_check enabled",
                        "ERROR | failed authorization", "No valid Arnold license found",
                        "Arnold licence was not obtained", "license checkout timed out",
                        "Could not obtain a license"):
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, "watermark or licence failure"):
                self.run_with_log(message)
        self.assertFalse(self.path.exists())

    def fake_kick(self, watermarked_runs):
        """An executable kick that writes Arnold's watermark warning on its first watermarked_runs runs."""
        kick = self.root / "kick"
        kick.write_text(
            f"#!{sys.executable}\n"
            "import sys\nfrom pathlib import Path\n"
            f"count = Path({str(self.root / 'runs')!r})\n"
            "runs = int(count.read_text()) + 1 if count.exists() else 1\n"
            "count.write_text(str(runs))\n"
            f"if runs <= {watermarked_runs}:\n"
            "    print('00:00:30   116MB WARNING | rendering with watermarks because of failed authorization:')\n"
            "print('00:00:31   116MB         | render done')\n"
        )
        kick.chmod(0o755)
        return kick

    def test_licence_failure_runs_kick_once_more(self):
        kick = self.fake_kick(watermarked_runs=1)
        log_path = self.root / "arnold.kick.log"
        with patch("builtins.print") as printed:
            ref.run_kick([str(kick), "-i", "scene.ass"], log_path, self.root)
        self.assertEqual((self.root / "runs").read_text(), "2")
        self.assertNotIn("watermarks", log_path.read_text())
        self.assertIn("watermarks", (self.root / "arnold.kick.licence-retry.log").read_text())
        self.assertEqual(printed.call_count, 1)
        self.assertIn("running kick again", printed.call_args.args[0])

    def test_licence_failure_twice_still_fails(self):
        kick = self.fake_kick(watermarked_runs=2)
        with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "watermark or licence failure"):
            ref.run_kick([str(kick)], self.root / "arnold.kick.log", self.root)
        self.assertEqual((self.root / "runs").read_text(), "2")

    def test_other_kick_failures_are_not_retried(self):
        with patch.object(ref.subprocess, "run", return_value=subprocess.CompletedProcess([], 3)) as run, \
                self.assertRaisesRegex(RuntimeError, "kick exited with status 3"):
            ref.run_kick(["kick"], self.root / "kick.log", self.root)
        self.assertEqual(run.call_count, 1)

    def test_reports_kick_exit_status_and_log(self):
        with self.assertRaisesRegex(RuntimeError, r"(?s)kick exited with status 2 .*kick\.log.*malformed scene"):
            self.run_with_log("ERROR | malformed scene", returncode=2)

    def test_cycles_samples_round_to_arnold_aa_and_reach_kick(self):
        aa = ref.aa_samples(80)
        self.assertEqual(aa, 9)
        self.assertEqual(ref.aa_samples(64), 8)
        ass, exr = self.root / "scene.ass", self.root / "reference.exr"
        with patch.object(ref, "run_kick") as run:
            ref.render_ass("kick", ass, exr, 320, 180, aa)
        run.assert_called_once_with(["kick", "-dw", "-dp", "-i", str(ass), "-o", str(exr),
                                     "-r", "320", "180", "-as", "9", "-v", "2"],
                                    exr.with_suffix(".kick.log"), self.root, env=None)

    def test_kick_runs_without_autodesk_analytics_unless_the_caller_says_otherwise(self):
        log = self.root / "kick.log"
        with patch.object(ref.subprocess, "run", return_value=Mock(returncode=0)) as run, \
                patch.dict(os.environ, {"KEEP_ME": "1"}, clear=False):
            os.environ.pop("ARNOLD_ADP_DISABLE", None)
            ref._kick(["kick"], log, self.root)
            self.assertEqual(run.call_args.kwargs["env"]["ARNOLD_ADP_DISABLE"], "1")
            self.assertEqual(run.call_args.kwargs["env"]["KEEP_ME"], "1")
            ref._kick(["kick"], log, self.root, env={"ARNOLD_ADP_DISABLE": "0"})
            self.assertEqual(run.call_args.kwargs["env"], {"ARNOLD_ADP_DISABLE": "0"})

    def test_render_ass_places_plugin_path_before_input_and_clears_dyld(self):
        ass, exr = self.root / "scene.ass", self.root / "reference.exr"
        with patch.dict(os.environ, {"DYLD_LIBRARY_PATH": "/bad/path", "KEEP_ME": "1"}, clear=False), \
             patch.object(ref, "run_kick") as run:
            ref.render_ass("kick", ass, exr, 320, 180, 4, plugin_path="/bifrost/plugins")
        args, kwargs = run.call_args
        cmd = args[0]
        self.assertLess(cmd.index("-l"), cmd.index("-i"))
        self.assertEqual(cmd[cmd.index("-l") + 1], "/bifrost/plugins")
        self.assertNotIn("DYLD_LIBRARY_PATH", kwargs["env"])
        self.assertEqual(kwargs["env"]["KEEP_ME"], "1")

    def test_reference_rendering_space_is_set_and_checked(self):
        cmds = Mock()
        cmds.colorManagementPrefs.side_effect = ["ACEScg", None, ref.REFERENCE_RENDERING_SPACE]
        self.assertEqual(ref.use_reference_rendering_space(cmds), "ACEScg")
        cmds.colorManagementPrefs.assert_any_call(edit=True, renderingSpaceName=ref.REFERENCE_RENDERING_SPACE)
        cmds.colorManagementPrefs.side_effect = ["ACEScg", None, "ACEScg"]
        with self.assertRaisesRegex(RuntimeError, "rendering space"):
            ref.use_reference_rendering_space(cmds)
        # The colour manager node is exported (image colour spaces), not only the 255 node types.
        self.assertEqual(ref.EXPORT_MASK & 0x0800, 0x0800)

    def test_auto_tx_fails_closed(self):
        cmds = Mock()
        cmds.objExists.return_value = False
        with self.assertRaisesRegex(RuntimeError, "missing defaultArnoldRenderOptions.autotx"):
            ref.disable_autotx(cmds)
        cmds.setAttr.assert_not_called()
        cmds.objExists.return_value = True
        cmds.getAttr.return_value = True
        with self.assertRaisesRegex(RuntimeError, "still enabled"):
            ref.disable_autotx(cmds)
        cmds.getAttr.return_value = False
        ref.disable_autotx(cmds)
        cmds.setAttr.assert_any_call("defaultArnoldRenderOptions.autotx", False)
        # Existing .tx files beside textures are not used either (Moldavite writes unconverted ones).
        cmds.setAttr.assert_called_with("defaultArnoldRenderOptions.use_existing_tiled_textures", False)

    def test_dome_keeps_transform_file_exposure_and_group(self):
        cmds = Mock()
        cmds.listRelatives.return_value = ["|dome"]
        cmds.ls.return_value = ["|dome|replacement"]
        cmds.connectionInfo.return_value = "hdr.outColor"
        cmds.xform.return_value = [1] * 16
        cmds.getAttr.side_effect = {"|dome|old.visibility": True, "hdr.colorSpace": "Raw"}.__getitem__
        lights = SimpleNamespace(read_maya_light=Mock(return_value=dict(
            texture_node="hdr", texture="studio.exr", intensity=0.65, exposure=1.5)),
            light_group=Mock(return_value="sky"), camera_visibility=Mock(return_value=(False, None)))
        with patch.dict(sys.modules, {"maya_usd_lights": lights}):
            dome = ref.replace_with_arnold_dome(cmds, "|dome|old", camera_enabled=False)
        cmds.createNode.assert_called_once_with("aiSkyDomeLight", name="oldArnold", parent="|dome")
        cmds.connectAttr.assert_called_once_with("hdr.outColor", "|dome|replacement.color", force=True)
        cmds.setAttr.assert_any_call("|dome|replacement.intensity", 0.65)
        cmds.setAttr.assert_any_call("|dome|replacement.aiExposure", 1.5)
        cmds.setAttr.assert_any_call("|dome|replacement.camera", 0.0)
        cmds.setAttr.assert_any_call("|dome|replacement.aiAov", "sky", type="string")
        cmds.delete.assert_called_once_with("|dome|old")
        self.assertEqual((dome["texture_color_space"], dome["light_group"]), ("Raw", "sky"))

    def test_store_merges_and_sorts(self):
        other = {"cases": {"z": 1, "a": 2}, "meta": {"date": "first"}}
        ref.store("verify_z", other["cases"], other["meta"])
        ref.store("verify_a", {"case": 3}, {"date": "old"})
        updated = {"cases": {"x": 4, "b": 5}, "meta": {"date": "new"}}
        ref.store("verify_a", updated["cases"], updated["meta"])
        expected = {"verify_a": updated, "verify_z": other}
        self.assertEqual(self.path.read_text(), json.dumps(expected, indent=2, sort_keys=True) + "\n")
        self.assertEqual(ref.load("verify_a"), updated["cases"])

    def test_missing_test_has_refresh_command(self):
        command = r"SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_missing\.py"
        with self.assertRaisesRegex(RuntimeError, command):
            ref.load("verify_missing")
        ref.store("verify_other", {"case": 1}, {})
        with self.assertRaisesRegex(RuntimeError, command):
            ref.load("verify_missing")

    def test_missing_case_has_refresh_command(self):
        ref.store("verify_case", {"old": 1}, {})
        with self.assertRaisesRegex(RuntimeError, r"missing cases: new.*mayapy tests/verify_case\.py"):
            ref.load("verify_case", required_cases=("old", "new"))

    def test_refresh_requires_exact_opt_in(self):
        with patch.dict(os.environ, clear=True):
            self.assertFalse(ref.refresh_requested())
            os.environ["SILICA_ARNOLD_REFRESH"] = "true"
            self.assertFalse(ref.refresh_requested())
            os.environ["SILICA_ARNOLD_REFRESH"] = "1"
            self.assertTrue(ref.refresh_requested())

    def test_refresh_metadata_uses_kick_version_date_and_command(self):
        cmds = Mock()
        cmds.pluginInfo.side_effect = ["5.6.0", RuntimeError("MtoA version unavailable")]
        with patch.object(ref.subprocess, "run") as run, patch.object(sys, "argv", ["verify.py", "--keep", "test logs"]):
            run.return_value.stdout = "Arnold 7.5.4.0 [abcdef] darwin/arm64"
            meta = ref.refresh_metadata("verify_case", "kick", cmds, "2026-11-23")
            without_mtoa = ref.refresh_metadata("verify_case", "kick", cmds, "2026-11-24")
        run.assert_called_with(["kick", "-av"], check=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        self.assertEqual(meta, {"kick_version": "7.5.4.0", "mtoa_version": "5.6.0", "date": "2026-11-23",
                                "command": "SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_case.py --keep 'test logs'"})
        self.assertNotIn("mtoa_version", without_mtoa)
