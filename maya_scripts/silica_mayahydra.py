"""Moldavite's own MayaHydra build in place of Autodesk's (option A+, spike/mayahydra/README.md).

Moldavite.mod gets a "+ MAYAHYDRA" section pointing at our build (spike/mayahydra/build-mayahydra.zsh).
Maya keeps the first module of a name it finds and Moldavite.mod (user preferences) is read before
MayaUSD's mayausd.mod, so that section replaces Autodesk's MayaHydra for every Hydra viewport. Our
build is linked against one MayaUSD install, recorded in its silica-mayahydra.json; three guards:

1. install-maya-module.zsh writes the section only when Maya's active MayaUSD is that one
   (``section_for`` / ``python silica_mayahydra.py section ...``);
2. at every Maya start (userSetup.py) ``startup_check`` removes the section from Moldavite.mod when
   Maya runs another MayaUSD, and asks for a restart (the next start uses Autodesk's MayaHydra);
3. the plug-in itself refuses to initialize on another MayaUSD/USD, or when USD's "mayaHydraLib"
   plugInfo is not ours (silicaRuntimeProblem in mayahydra-silica.patch).

SILICA_MAYAHYDRA_DIR picks the build (default ~/silica-build/mayahydra/install). The installer writes the
section only with SILICA_MAYAHYDRA=1 for now (the user's own Maya switches when they decide);
SILICA_MAYAHYDRA=0 also makes section_for refuse.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MANIFEST = "silica-mayahydra.json"
SECTION = "MAYAHYDRA"


def install_dir(env=os.environ) -> Path | None:
    """Our MayaHydra build, if there is one with a manifest."""
    root = Path(env.get("SILICA_MAYAHYDRA_DIR") or Path.home() / "silica-build/mayahydra" / "install").expanduser()
    return root if (root / MANIFEST).is_file() else None


def read_manifest(root: Path) -> dict:
    return json.loads((Path(root) / MANIFEST).read_text())


def _real(path) -> str:
    return os.path.realpath(str(path)) if path else ""


def matches(manifest: dict, mayausd_lib) -> bool:
    """Is MAYAUSD_LIB (Maya's active MayaUSD lib folder) the one the build was made for?"""
    return bool(mayausd_lib) and _real(manifest.get("mayausd_lib")) == _real(mayausd_lib)


def section_text(root: Path, manifest: dict) -> str:
    """The Moldavite.mod section that puts our build in MayaUSD's MAYAHYDRA module's place (the same
    entries as MayaUSD 0.38.0's; no empty "icons:" style lines, after which Maya drops the rest)."""
    return (f"+ {SECTION} {manifest['mayahydra']} {Path(root).resolve()}\n"
            "plug-ins: lib/maya\n"
            "scripts: scripts\n"
            "PXR_PLUGINPATH_NAME+:=lib/usd\n"
            "MAYA_RENDER_DESC_PATH+:=renderDesc\n"
            "PYTHONPATH+:=scripts\n")


def section_for(mayausd_lib, env=os.environ) -> tuple[str, str]:
    """(section text or "", reason) for the installer."""
    if env.get("SILICA_MAYAHYDRA", "1") == "0":
        return "", "SILICA_MAYAHYDRA=0: Autodesk's MayaHydra stays"
    root = install_dir(env)
    if root is None:
        return "", "no Moldavite MayaHydra build (spike/mayahydra/build-mayahydra.zsh)"
    manifest = read_manifest(root)
    if not matches(manifest, mayausd_lib):
        return "", (f"Moldavite's MayaHydra was built for MayaUSD {manifest.get('mayausd_version')} "
                    f"({manifest.get('mayausd_lib')}), Maya runs {mayausd_lib or 'no MayaUSD'}: Autodesk's stays")
    return section_text(root, manifest), f"Moldavite's MayaHydra ({root}) for MayaUSD {manifest.get('mayausd_version')}"


def split_sections(text: str) -> list[str]:
    """A .mod file's sections, each starting at a "+ " line (anything before the first stays first)."""
    sections, current = [], []
    for line in text.splitlines(keepends=True):
        if line.startswith("+") and current:
            sections.append("".join(current))
            current = []
        current.append(line)
    if current:
        sections.append("".join(current))
    return sections


def _is_ours(section: str) -> bool:
    head = section.split("\n", 1)[0].split()
    return len(head) >= 4 and head[0] == "+" and head[1] == SECTION and (Path(" ".join(head[3:])) / MANIFEST).is_file()


def without_section(text: str) -> str:
    """TEXT without our MAYAHYDRA section(s); another MAYAHYDRA section is kept."""
    return "".join(s for s in split_sections(text) if not _is_ours(s))


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.silica-tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def startup_check(cmds=None) -> dict:
    """At Maya start (userSetup.py): when MAYAHYDRA is our build but Maya runs another MayaUSD than
    the build's, remove our section from the .mod file that defines it and ask for a restart.
    Never raises; returns what it found."""
    try:
        if cmds is None:
            from maya import cmds
        root = cmds.moduleInfo(moduleName=SECTION, path=True)
        if not root or not (Path(root) / MANIFEST).is_file():
            return {"state": "autodesk"}
        manifest = read_manifest(Path(root))
        mayausd = cmds.moduleInfo(moduleName="MayaUSD_LIB", path=True)
        active = f"{mayausd}/lib" if mayausd else ""
        if matches(manifest, active):
            return {"state": "ours", "mayausd_lib": _real(active)}
        mod_file = Path(cmds.moduleInfo(moduleName=SECTION, definition=True))
        text = mod_file.read_text()
        kept = without_section(text)
        removed = kept != text
        if removed:
            write_atomic(mod_file, kept)
        message = (f"Moldavite's MayaHydra was built for MayaUSD {manifest.get('mayausd_version')}; this Maya runs "
                   f"the MayaUSD in {active or 'no MayaUSD'}. Moldavite switched back to Autodesk's MayaHydra"
                   f"{' (' + str(mod_file) + ')' if removed else ''}: restart Maya. Hydra viewports stay off "
                   "until then; reinstall Moldavite for this MayaUSD to get its MayaHydra fixes back.")
        _tell(message)
        return {"state": "removed" if removed else "mismatch", "mod_file": str(mod_file),
                "built_for": manifest.get("mayausd_lib"), "active": _real(active), "message": message}
    except Exception as exc:  # never break Maya's startup
        print(f"[Moldavite] MayaHydra check skipped: {exc}", file=sys.stderr)
        return {"state": "error", "error": str(exc)}


def _tell(message: str) -> None:
    print(f"[Moldavite] {message}", file=sys.stderr)
    try:
        from maya import cmds, utils
        if cmds.about(batch=True):
            return
        utils.executeDeferred(lambda: cmds.confirmDialog(title="Moldavite: MayaHydra", message=message, button=["OK"]))
    except Exception:
        pass


def active_mayausd_lib() -> str:
    """Maya's active MayaUSD lib folder, asked from a standalone Maya (MAYA_APP_DIR, MAYA_MODULE_PATH
    as the caller set them)."""
    import maya.standalone
    maya.standalone.initialize()
    from maya import cmds
    path = cmds.moduleInfo(moduleName="MayaUSD_LIB", path=True)
    return f"{path}/lib" if path else ""


def _main(argv: list[str]) -> int:
    # mayapy silica_mayahydra.py section [MAYAUSD_LIB]: the Moldavite.mod section on stdout (nothing when
    # Autodesk's MayaHydra stays), the reason on stderr. Without MAYAUSD_LIB a standalone Maya is asked.
    if len(argv) in (2, 3) and argv[1] == "section":
        text, reason = section_for(argv[2] if len(argv) == 3 else active_mayausd_lib())
        print(f"SILICA_MAYAHYDRA_REASON {reason}", file=sys.stderr)
        sys.stdout.write(text)
        sys.stdout.flush()
        if len(argv) == 2:
            os._exit(0)  # a standalone Maya: skip its slow exit
        return 0
    print("usage: mayapy silica_mayahydra.py section [MAYAUSD_LIB]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
