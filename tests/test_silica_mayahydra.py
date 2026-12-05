"""Moldavite's MayaHydra in place of Autodesk's (silica_mayahydra, option A+), without Maya: the
installer's section only for the MayaUSD the build was made for, and the startup check that takes
our section (and only ours) out of the .mod file on another MayaUSD.

tests/verify_silica_mayahydra.py runs the installer and the check in mayapy with temporary
preferences, and loads the plug-in (its own refusal on another MayaUSD or plugInfo).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import silica_mayahydra as mh  # noqa: E402

SILICA = "+ MAYAVERSION:2027 Moldavite 1.0 /x/Silica-Maya\nscripts: maya_scripts\nCYCLES_DEVICE = METAL\n"


class FakeCmds:
    def __init__(self, modules: dict, definitions: dict):
        self.modules, self.definitions = modules, definitions

    def moduleInfo(self, moduleName, path=False, definition=False):
        return self.definitions.get(moduleName, "") if definition else self.modules.get(moduleName, "")

    def about(self, batch=False):
        return True


class SilicaMayaHydraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="silica-mh-"))
        self.install = self.tmp / "install"
        self.install.mkdir()
        self.new = self.tmp / "mayausd-0.38" / "MayaUSD"
        self.old = self.tmp / "mayausd-0.37" / "MayaUSD"
        for d in (self.new, self.old):
            (d / "lib").mkdir(parents=True)
        (self.install / mh.MANIFEST).write_text(json.dumps(
            {"mayahydra": "0.8.3", "mayausd_version": "0.38.0", "mayausd_lib": str(self.new / "lib")}))
        self.env = {"SILICA_MAYAHYDRA_DIR": str(self.install)}
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_section_only_for_the_build_mayausd(self):
        text, reason = mh.section_for(str(self.new / "lib"), self.env)
        self.assertTrue(text.startswith(f"+ MAYAHYDRA 0.8.3 {self.install.resolve()}\n"), text)
        for line in ("plug-ins: lib/maya", "scripts: scripts", "PXR_PLUGINPATH_NAME+:=lib/usd"):
            self.assertIn(line + "\n", text)
        self.assertNotIn("icons:", text)  # an empty "name:" line made Maya drop the lines after it
        self.assertEqual(mh.section_for(str(self.old / "lib"), self.env)[0], "")
        self.assertEqual(mh.section_for("", self.env)[0], "")
        self.assertEqual(mh.section_for(str(self.new / "lib"), {**self.env, "SILICA_MAYAHYDRA": "0"})[0], "")
        self.assertEqual(mh.section_for(str(self.new / "lib"), {"SILICA_MAYAHYDRA_DIR": str(self.tmp / "none")})[0], "")
        # The same folder through a symlink still matches.
        link = self.tmp / "link"
        link.symlink_to(self.new)
        self.assertTrue(mh.section_for(str(link / "lib"), self.env)[0])

    def test_without_section_keeps_everything_else(self):
        ours = mh.section_text(self.install, {"mayahydra": "0.8.3"})
        other = "+ MAYAHYDRA 0.8.3 /Applications/Autodesk/other\nplug-ins: lib/maya\n"
        self.assertEqual(mh.without_section(SILICA + ours), SILICA)
        self.assertEqual(mh.without_section(ours + SILICA), SILICA)
        self.assertEqual(mh.without_section(SILICA + other), SILICA + other)  # not ours: kept
        self.assertEqual(mh.without_section(SILICA), SILICA)

    def write_mod(self) -> Path:
        mod = self.tmp / "Moldavite.mod"
        mod.write_text(SILICA + mh.section_text(self.install, {"mayahydra": "0.8.3"}))
        return mod

    def test_startup_check_matching(self):
        mod = self.write_mod()
        cmds = FakeCmds({"MAYAHYDRA": str(self.install), "MayaUSD_LIB": str(self.new)}, {"MAYAHYDRA": str(mod)})
        self.assertEqual(mh.startup_check(cmds)["state"], "ours")
        self.assertIn("MAYAHYDRA", mod.read_text())

    def test_startup_check_other_mayausd_removes_our_section(self):
        mod = self.write_mod()
        cmds = FakeCmds({"MAYAHYDRA": str(self.install), "MayaUSD_LIB": str(self.old)}, {"MAYAHYDRA": str(mod)})
        got = mh.startup_check(cmds)
        self.assertEqual(got["state"], "removed", got)
        self.assertEqual(mod.read_text(), SILICA)
        self.assertIn("restart Maya", got["message"])
        self.assertFalse(list(self.tmp.glob(".Moldavite.mod.silica-tmp")))

    def test_startup_check_leaves_autodesk_alone(self):
        cmds = FakeCmds({"MAYAHYDRA": "/Applications/Autodesk/mayausd/x/MayaUSD", "MayaUSD_LIB": str(self.old)}, {})
        self.assertEqual(mh.startup_check(cmds)["state"], "autodesk")

    def test_startup_check_never_raises(self):
        class Broken:
            def moduleInfo(self, **kw):
                raise RuntimeError("no Maya")
        self.assertEqual(mh.startup_check(Broken())["state"], "error")


if __name__ == "__main__":
    unittest.main()
