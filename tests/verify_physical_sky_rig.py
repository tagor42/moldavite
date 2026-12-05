"""Moldavite > Create Physical Sky & Sun run twice in one scene (user report, 3 Dec).

The second call failed with "More than one object matches name: Silica_PhysicalSky_DomeShape":
Maya names a new light's shape after the transform's base name, so the short shape name of the
second rig repeats the first. It left a dome and a texture without the sun and the rig group.
Checks that both calls build a complete rig (dome with the sky texture, sun at its elevation) and
return names that exist.
Run with mayapy: mayapy tests/verify_physical_sky_rig.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]


def check(cmds, silica, work: Path) -> list[str]:
    cmds.file(new=True, force=True)
    cmds.workspace(str(work), openWorkspace=True)
    failures = []
    rigs = [silica.create_physical_sky_sun(), silica.create_physical_sky_sun(elevation=20.0)]
    if rigs[0]["rig"] == rigs[1]["rig"]:
        failures.append(f"both calls returned the same rig {rigs[0]['rig']}")
    for index, (rig, elevation) in enumerate(zip(rigs, (32.0, 20.0))):
        missing = [key for key in ("rig", "sky", "sun") if not cmds.objExists(rig[key])]
        if missing:
            failures.append(f"rig {index}: {missing} do not exist: {rig}")
            continue
        kids = cmds.listRelatives(rig["rig"], children=True, fullPath=True) or []
        types = [cmds.nodeType((cmds.listRelatives(kid, shapes=True, fullPath=True) or [kid])[0]) for kid in kids]
        if types != ["ambientLight", "directionalLight"]:
            failures.append(f"rig {index}: children {types}, expected ambientLight and directionalLight")
        dome = cmds.listRelatives(rig["sky"], shapes=True, fullPath=True)[0]
        texture = cmds.listConnections(f"{dome}.color", source=True, destination=False) or []
        if not texture or not Path(cmds.getAttr(f"{texture[0]}.fileTextureName")).is_file():
            failures.append(f"rig {index}: dome color is not connected to an existing sky file: {texture}")
        if abs(cmds.getAttr(f"{rig['sun']}.rotateX") + elevation) > 1e-4:
            failures.append(f"rig {index}: sun rotateX {cmds.getAttr(rig['sun'] + '.rotateX')}, expected {-elevation}")
    return failures


def main() -> int:
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    maya.standalone.initialize(name="python")
    from maya import cmds

    import silica_maya as silica

    with TemporaryDirectory(prefix="silica-sky-rig-") as tmp:
        failures = check(cmds, silica, Path(tmp))
    for failure in failures:
        print(f"FAIL {failure}")
    if failures:
        # An exception, not SystemExit: mayapy can exit zero after maya.standalone (the suite's
        # wrapper turns an exception into exit 1).
        raise RuntimeError(f"{len(failures)} Physical Sky & Sun rig check(s) failed")
    print("PASS Physical Sky & Sun: two rigs in one scene, both complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
