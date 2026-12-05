"""Unit tests for P4.3 Collect Diagnostics (silica_diagnostics.py)."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_MAYA_SCRIPTS = Path(__file__).resolve().parent.parent / "maya_scripts"
if str(REPO_MAYA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(REPO_MAYA_SCRIPTS))

import silica_diagnostics as diag


class CollectDiagnosticsTests(unittest.TestCase):
    def test_default_zip_excludes_crash_reports_and_redacts_secrets_and_external_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "fake_user_home"
            fake_home.mkdir()
            log_dir = fake_home / "renders"
            log_dir.mkdir()
            crash_dir = fake_home / "Library" / "Logs" / "DiagnosticReports"
            crash_dir.mkdir(parents=True)

            (log_dir / "shot01.queue.log").write_text(
                f"Rendering from {fake_home}/projects/hero.ma\n"
                f"Client volume: /Volumes/ClientConfidential/TopSecretFilm/shot01.ma\n"
                f"App path: /Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy\n",
                encoding="utf-8",
            )
            (log_dir / "hero_albedo.exr").write_bytes(b"FAKE_EXR_DATA")
            (log_dir / "hero.ma").write_text("//Maya ASCII\n", encoding="utf-8")
            (crash_dir / "Maya-2026-12-04-MyWorkstation.ips").write_text(
                '{"app_name":"Maya"}\n{"procName":"Maya"}\n', encoding="utf-8"
            )
            mod_file = fake_home / "Moldavite.mod"
            mod_file.write_text(f"+ Moldavite 1.0 {fake_home}/Silica\n", encoding="utf-8")

            env = {
                "SILICA_CYCLES_DIR": f"{fake_home}/silica-build/cycles",
                "SILICA_API_TOKEN": "sk-proj-supersecret999999999999",
                "SILICA_LICENSE_KEY": "LIC-9999-SECRET",
                "CYCLES_OPAQUE_VAL": "ghp_1234567890abcdef1234567890abcdef",
                "MAYA_APP_DIR": f"{fake_home}/mayaapp",
                "OCIO": "/Volumes/ClientConfidential/ocio/config.ocio",
                "UNRELATED_SECRET": "do_not_include",
            }
            out_zip = root / "diag.zip"
            res = diag.collect_diagnostics_zip(
                output_zip=out_zip,
                include_scene_assets=False,
                cmds_mod=None,
                env=env,
                home_dir=fake_home,
                log_dirs=[log_dir],
                crash_dirs=[crash_dir],
                module_file=mod_file,
            )
            self.assertEqual(res, out_zip)
            self.assertTrue(out_zip.is_file())

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                for req in (
                    "versions.json",
                    "settings.json",
                    "scene_check.json",
                    "environment.json",
                    "module/Moldavite.mod",
                    "logs/shot01.queue.log",
                    "manifest.json",
                ):
                    self.assertIn(req, names, f"Missing {req} in diagnostics zip")

                # Crash reports are opt-in and excluded by default
                self.assertFalse(any(n.startswith("crash_reports/") for n in names), names)

                # No geometry or textures included by default
                for name in names:
                    self.assertNotIn(Path(name).suffix.lower(), diag.SCENE_ASSET_EXTENSIONS)

                # Home path, external /Volumes path, and all secrets redacted/dropped everywhere
                for name in names:
                    txt = zf.read(name).decode("utf-8", errors="replace")
                    self.assertNotIn(str(fake_home), txt, f"Unredacted home path in {name}")
                    self.assertNotIn("ClientConfidential", txt, f"Unredacted external path in {name}")
                    self.assertNotIn("supersecret", txt, f"Leaked token in {name}")
                    self.assertNotIn("LIC-9999-SECRET", txt, f"Leaked license in {name}")
                    self.assertNotIn("ghp_1234567890", txt, f"Leaked ghp token in {name}")
                    self.assertNotIn("do_not_include", txt, f"Leaked unrelated env in {name}")

                env_json = json.loads(zf.read("environment.json").decode("utf-8"))
                self.assertEqual(env_json["SILICA_CYCLES_DIR"], "~/silica-build/cycles")
                self.assertEqual(env_json["OCIO"], "<REDACTED_PATH>")
                self.assertNotIn("SILICA_API_TOKEN", env_json)
                self.assertNotIn("SILICA_LICENSE_KEY", env_json)
                self.assertNotIn("CYCLES_OPAQUE_VAL", env_json)

                log_txt = zf.read("logs/shot01.queue.log").decode("utf-8")
                self.assertIn("~/projects/hero.ma", log_txt)
                self.assertIn("<REDACTED_PATH>", log_txt)
                self.assertIn("/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy", log_txt)

    def test_opt_in_ips_crash_report_strips_environment_block_with_secret_and_anonymizes_filename(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "fake_user_home"
            fake_home.mkdir()
            crash_dir = fake_home / "Library" / "Logs" / "DiagnosticReports"
            crash_dir.mkdir(parents=True)

            # Real macOS .ips v2 two-JSON-object structure with an environment block containing secrets
            ips_header = json.dumps({
                "app_name": "Maya",
                "timestamp": "2026-12-04 12:00:00.00 +0300",
                "app_version": "2027.3",
            })
            ips_body = json.dumps({
                "procName": "Maya",
                "procPath": f"{fake_home}/Applications/Maya",
                "externalAsset": "/Volumes/ClientConfidential/assets/hero.usd",
                "environment": {
                    "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                    "GITHUB_TOKEN": "ghp_SUPERSECRETCRASHTOKEN1234567890",
                    "PATH": "/usr/bin:/bin",
                },
                "exception": {"type": "EXC_BAD_ACCESS", "signal": "SIGSEGV"},
            }, indent=2)
            crash_file = crash_dir / "Maya-2026-12-04-MacBookProSecretHost.ips"
            crash_file.write_text(ips_header + "\n" + ips_body + "\n", encoding="utf-8")

            out_zip = root / "diag_crash.zip"
            diag.collect_diagnostics_zip(
                output_zip=out_zip,
                include_crash_reports=True,
                cmds_mod=None,
                env={},
                home_dir=fake_home,
                log_dirs=[],
                crash_dirs=[crash_dir],
            )
            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                # Filename is anonymized (no machine hostname)
                self.assertIn("crash_reports/crash_01.ips", names)
                self.assertNotIn("crash_reports/Maya-2026-12-04-MacBookProSecretHost.ips", names)
                crash_txt = zf.read("crash_reports/crash_01.ips").decode("utf-8")
                self.assertNotIn("AWS_SECRET_ACCESS_KEY", crash_txt)
                self.assertNotIn("wJalrXUtnFEMI", crash_txt)
                self.assertNotIn("ghp_SUPERSECRETCRASHTOKEN", crash_txt)
                self.assertNotIn("ClientConfidential", crash_txt)
                self.assertNotIn(str(fake_home), crash_txt)
                self.assertIn("<STRIPPED_ENV>", crash_txt)
                self.assertIn("EXC_BAD_ACCESS", crash_txt)

    def test_urls_are_not_treated_as_paths(self):
        import silica_diagnostics as d
        self.assertEqual(d.redact_paths_in_text("see https://example.com/a/b", home_dir="/Users/x"),
                         "see https://example.com/a/b")

    def test_path_redaction_covers_spaces_temp_dirs_and_keeps_system_paths(self):
        red = diag.redact_paths_in_text
        txt = red("open failed: /Volumes/Client Project/shot.ma, retrying", home_dir="/Users/nobody")
        self.assertNotIn("Project", txt)
        self.assertNotIn("shot.ma", txt)
        self.assertNotIn("Client", txt)
        self.assertIn("<REDACTED_PATH>", txt)
        self.assertIn(", retrying", txt)
        quoted = red('File "/Volumes/My Drive/Acme Film/a b.exr" missing', home_dir="/Users/nobody")
        self.assertNotIn("Acme", quoted)
        self.assertNotIn("Drive", quoted)
        self.assertTrue(quoted.endswith('" missing'), quoted)
        tmp = red("scene /tmp/acme_hero/shot.usd, cached", home_dir="/Users/nobody")
        self.assertNotIn("acme_hero", tmp)
        self.assertTrue(tmp.endswith(", cached"), tmp)
        pvt = red("x=/private/var/folders/ab/cd1234/T/jane_doe_proj/out.exr\nnext", home_dir="/Users/nobody")
        self.assertNotIn("jane_doe_proj", pvt)
        self.assertNotIn("/private/var/folders", pvt)
        self.assertTrue(pvt.endswith("\nnext"), pvt)
        for p in ("/private/tmp/x/y", "/var/folders/aa/bb/T/z", "/Library/Application Support/Autodesk/modules/x"):
            self.assertIn("<REDACTED_PATH>", red(p, home_dir="/Users/nobody"), p)
        for safe in ("/Applications/Autodesk/maya2027/bin/maya", "/System/Library/Foo/bar",
                     "/usr/lib/libc.dylib", "/bin/zsh/x", "/sbin/mount/x", "/Library/Frameworks/Python.framework/x"):
            self.assertEqual(red(f"at {safe}", home_dir="/Users/nobody"), f"at {safe}")
        # A private path after a readable system path on the same line is still redacted.
        mixed = red("/usr/lib/libc.dylib /Volumes/Secret Co/a.ma", home_dir="/Users/nobody")
        self.assertTrue(mixed.startswith("/usr/lib/libc.dylib "), mixed)
        self.assertNotIn("Secret", mixed)
        # Home becomes "~"; nothing of the original home path is left.
        home = red("/Users/jane/My Projects/x.ma", home_dir="/Users/jane")
        self.assertNotIn("jane", home)
        self.assertTrue(home.startswith("~/"), home)

    def test_no_sys_path_mutation(self):
        src = (REPO_MAYA_SCRIPTS / "silica_diagnostics.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("append", "insert"):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "path":
                    self.fail("silica_diagnostics.py must not mutate sys.path")


if __name__ == "__main__":
    unittest.main()
