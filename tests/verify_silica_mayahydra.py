"""Moldavite's MayaHydra in place of Autodesk's, end to end in mayapy (option A+, silica_mayahydra):
the installer, Moldavite's startup check and the plug-in's own refusal, all with temporary
preferences (the user's Moldavite.mod is never touched; SILICA_CYCLES_DIR points nowhere so the
installer leaves the Cycles build alone).

1. install: install-maya-module.zsh writes Moldavite.mod with our MAYAHYDRA section (Maya runs the
   MayaUSD the build was made for);
2. ours: a Maya started with it runs our mayaHydra, the startup check says "ours";
3. other MayaUSD: 0.37.0 (still installed) as an update would install it, read after Moldavite.mod
   and before /Users/Shared's 0.38.0 (its mayausd.mod, paths made absolute, in MAYA_APP_DIR/modules).
   The startup check removes the section and asks for a restart; in that session our plug-in refuses to initialize
   (with the reason) and Maya goes on; the next start runs that MayaUSD's own MayaHydra;
4. the installer with MayaUSD 0.37.0 active writes no section, and none without SILICA_MAYAHYDRA=1
   (opt-in until the user switches their own Maya);
5. a studio PXR_PLUGINPATH_NAME that lists MayaUSD's lib/usd first: our plug-in refuses (the
   other "mayaHydraLib" plugInfo) instead of USD aborting Maya.

  python3 tests/verify_silica_mayahydra.py      (skips without ~/silica-build/mayahydra/install)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import silica_mayahydra as mh  # noqa: E402

MAYAPY = "/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy"
OLD = Path("/Applications/Autodesk/mayausd/maya2027/0.37.0_202606101214-3bb5562")
CURRENT_USD = Path("/Applications/Autodesk/mayausd/maya2027/0.38.0_202610071136-3abe23c/mayausd/MayaUSD/lib/usd")

CHILD = r'''
import json, os, sys
import maya.standalone
maya.standalone.initialize()   # runs Moldavite's userSetup.py (the startup check)
from maya import cmds
import silica_mayahydra
out = {"module": cmds.moduleInfo(moduleName="MAYAHYDRA", path=True),
       "mayausd": cmds.moduleInfo(moduleName="MayaUSD_LIB", path=True),
       "check_again": silica_mayahydra.startup_check()["state"]}
try:
    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    cmds.loadPlugin("mayaHydra", quiet=True)
    out["loaded"] = cmds.pluginInfo("mayaHydra", q=True, path=True)
    out["renderers"] = list(cmds.mayaHydra(listRenderers=True) or [])
except Exception as exc:
    out["load_error"] = str(exc)  # Maya does not always raise for a failed initializePlugin
out["is_loaded"] = bool(cmds.pluginInfo("mayaHydra", q=True, loaded=True))
out["alive_after"] = cmds.about(version=True)
open(os.environ["MHF_OUT"], "w").write(json.dumps(out))
sys.stdout.flush()
os._exit(0)
'''


def install(prefs: Path, **env) -> tuple[str, str]:
    full = {**os.environ, "MAYA_APP_DIR": str(prefs), "SILICA_CYCLES_DIR": str(prefs / "no-cycles"),
            "SILICA_MAYAHYDRA": "1", **env}
    full.pop("MAYA_MODULE_PATH", None)
    full.update({k: v for k, v in env.items()})
    proc = subprocess.run(["zsh", str(PROJECT / "install-maya-module.zsh")], env=full,
                          capture_output=True, text=True, timeout=600, check=True)
    return (prefs / "2027/modules/Moldavite.mod").read_text(), proc.stdout + proc.stderr


def activate_old_mayausd(prefs: Path, on: bool) -> None:
    """MayaUSD 0.37.0's modules in MAYA_APP_DIR/modules: searched after MAYA_APP_DIR/2027/modules
    (Moldavite.mod), before /Users/Shared (0.38.0), like a newly installed MayaUSD."""
    target = prefs / "modules" / "mayausd-0.37.mod"
    if not on:
        target.unlink(missing_ok=True)
        return
    lines = []
    for line in (OLD / "mayausd.mod").read_text().splitlines():
        parts = line.split(" ", 3)
        if line.startswith("+ ") and len(parts) == 4 and not parts[3].startswith("/"):
            line = " ".join(parts[:3] + [str(OLD / parts[3])])
        lines.append(line)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")


def maya(prefs: Path, tmp: Path, name: str, **env) -> dict:
    script = tmp / "child.py"
    script.write_text(CHILD)
    out = tmp / f"{name}.json"
    full = {k: v for k, v in os.environ.items() if k not in ("MAYA_MODULE_PATH", "PXR_PLUGINPATH_NAME")}
    full.update(MAYA_APP_DIR=str(prefs), MHF_OUT=str(out), **env)
    proc = subprocess.run([MAYAPY, str(script)], env=full, capture_output=True, text=True, timeout=600, cwd=tmp)
    if not out.is_file():
        raise AssertionError(f"{name}: mayapy wrote nothing (exit {proc.returncode})\n{(proc.stdout + proc.stderr)[-2500:]}")
    result = json.loads(out.read_text())
    result["log"] = [l for l in (proc.stdout + proc.stderr).splitlines()
                     if "[Moldavite] Moldavite's MayaHydra" in l or "Moldavite's build) not loaded" in l]
    return result


def verify() -> dict:
    root = mh.install_dir()
    if root is None:
        print("SKIP Moldavite MayaHydra: no build (spike/mayahydra/build-mayahydra.zsh)")
        return {}
    root = root.resolve()
    report = {}
    with tempfile.TemporaryDirectory(prefix="silica-mh-") as tmp:
        tmp = Path(tmp)
        prefs = tmp / "prefs"

        # 1-2. Installed for the MayaUSD it was built for: our MayaHydra runs.
        mod, said = install(prefs)
        assert f"+ MAYAHYDRA 0.8.3 {root}\n" in mod, (mod, said)
        got = maya(prefs, tmp, "ours")
        assert Path(got["module"]).resolve() == root and got["check_again"] == "ours", got
        assert got["is_loaded"] and got.get("loaded", "").startswith(str(root)), got
        assert "HdStormRendererPlugin" in got["renderers"], got
        report["ours"] = {"installer": said.strip().splitlines()[0], "loaded": got["loaded"]}

        # 3. Another MayaUSD: the section goes, our plug-in refuses this session, the next start
        #    runs that MayaUSD's MayaHydra.
        if (OLD / "mayausd.mod").is_file():
            activate_old_mayausd(prefs, True)
            got = maya(prefs, tmp, "other")
            mod = (prefs / "2027/modules/Moldavite.mod").read_text()
            assert "MAYAHYDRA" not in mod and "+ MAYAVERSION:2027 Moldavite" in mod, mod
            assert Path(got["module"]).resolve() == root, got  # resolved before the check ran
            assert not got["is_loaded"] and got["alive_after"], got
            assert any("Moldavite's build) not loaded: it was built for the MayaUSD in" in l for l in got["log"]), got["log"]
            assert any("restart Maya" in l for l in got["log"]), got["log"]
            again = maya(prefs, tmp, "other-restart")
            assert "0.37.0_" in again["module"] and "0.37.0_" in again.get("loaded", ""), again
            report["other_mayausd"] = {"refused": [l for l in got["log"] if "not loaded" in l][0][:200],
                                       "after_restart": again["loaded"]}

            # 4. The installer with MayaUSD 0.37.0 active writes no section.
            mod, said = install(prefs)
            assert "MAYAHYDRA" not in mod and "built for MayaUSD 0.38.0" in said, said
            report["installer_other_mayausd"] = [l for l in said.splitlines() if l.startswith("MayaHydra:")][0]
            activate_old_mayausd(prefs, False)
        else:
            report["other_mayausd"] = "skipped: MayaUSD 0.37.0 not installed"
        for off in ("0", ""):  # opt-in: off, and unset (the default until the user switches)
            mod, said = install(prefs, SILICA_MAYAHYDRA=off)
            assert "MAYAHYDRA" not in mod and "SILICA_MAYAHYDRA=1" in said, said

        # 5. A studio PXR_PLUGINPATH_NAME with MayaUSD's lib/usd first: a refusal, not an abort.
        mod, _ = install(prefs)
        assert "MAYAHYDRA" in mod
        got = maya(prefs, tmp, "studio", PXR_PLUGINPATH_NAME=str(CURRENT_USD))
        assert not got["is_loaded"] and got["alive_after"], got
        assert any('USD\'s "mayaHydraLib" plug-in is' in l for l in got["log"]), got["log"]
        report["studio_pxr_pluginpath"] = [l for l in got["log"] if "not loaded" in l][0][:200]
    return report


if __name__ == "__main__":
    found = verify()
    if found:
        print("PASS Moldavite MayaHydra (A+)", json.dumps(found, indent=1))
