"""Read Arnold measurements from arnold_reference.json without running kick.

Refresh one entry with SILICA_ARNOLD_REFRESH=1 mayapy tests/<test>.py on a licensed host.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

REFERENCE_PATH = Path(__file__).with_suffix(".json")

_UNLICENSED = re.compile(
    r"\brender(?:ing|ed)?\s+with\s+(?:a\s+)?watermarks?\b"
    r"|\bwatermarked (?:images?|output|renders?)\b"
    r"|\bskip_license_check\b(?!\s*(?:is\s+|[:=]\s*)?(?:false|off|disabled|0)\b)"
    r"|\b(?:failed authori[sz]ation|authori[sz]ation failed)\b"
    r"|\b(?:no|without\s+an?)\s+(?:(?:valid|Arnold)\s+)*licen[cs]e\b"
    r"|\blicen[cs](?:e|ing)\b.*\b(?:fail\w*|error|denied|not (?:available|obtained|found|valid)"
    r"|unavailable|time[ -]?out|timed out|expired|was skipped)\b"
    r"|\b(?:could not|cannot|can't|unable to|failed to)\b.*\blicen[cs]e\b",
    re.IGNORECASE,
)


def refresh_requested() -> bool:
    return os.environ.get("SILICA_ARNOLD_REFRESH") == "1"


KEEP_RENDERING_SPACE_ENV = "SILICA_ARNOLD_KEEP_RENDERING_SPACE"


def keep_rendering_space_requested() -> bool:
    return os.environ.get(KEEP_RENDERING_SPACE_ENV) == "1"


# The Arnold licence check sometimes fails for one kick on this host and passes on the next (twice in the
# 25 Nov 2026 suites: "rendering with watermarks because of failed authorization"). kick then runs once more.
LICENCE_RETRY_PAUSE_SEC = 5.0


# Autodesk's analytics client (ADPClientService) queues every kick session; a day of suites and sweeps
# (~94,000 event files, 3.2 GB) grew it to 65 GB of memory at 100 % CPU (6 Dec 2026). kick honours
# ARNOLD_ADP_DISABLE (fewer files per run, measured); the caller's own value wins.
ADP_ENV = {"ARNOLD_ADP_DISABLE": "1"}


def _kick(cmd, log_path: Path, cwd: Path, *, env: dict | None = None) -> tuple[int, str | None]:
    """kick's exit status and the first watermark / licence failure line of its log (or None)."""
    env = {**ADP_ENV, **(os.environ if env is None else env)}
    with log_path.open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    unlicensed = next((line.strip() for line in log_path.read_text(errors="replace").splitlines()
                       if _UNLICENSED.search(line)), None)
    return result.returncode, unlicensed


# kick loads MtoA's xgen_procedural, which links libAdskSeExpr and libAdskXGen from Maya's XGen plug-in
# (and libOpenCLUtilities from Maya's MacOS folder); without these library paths an ASS with XGen descriptions fails ("node xgenProcedural is not installed").
MAYA_XGEN_LIB = Path("/Applications/Autodesk/maya2027/plug-ins/xgen/lib")
MAYA_MACOS = Path("/Applications/Autodesk/maya2027/Maya.app/Contents/MacOS")  # libOpenCLUtilities
MAYA_FRAMEWORKS = Path("/Applications/Autodesk/maya2027/Maya.app/Contents/Frameworks")  # Qt for XGen
# kick does not search MtoA's procedurals folder (xgen_procedural) on its own.
MTOA_PROCEDURALS = Path("/Applications/Autodesk/Arnold/mtoa/2027/procedurals")


def _ass_uses_xgen(cmd) -> bool:
    """True when the ASS file given to kick with -i contains an xgenProcedural node."""
    args = [str(a) for a in cmd]
    if "-i" not in args or args.index("-i") + 1 >= len(args):
        return False
    path = Path(args[args.index("-i") + 1])
    try:
        with path.open("rb") as f:
            tail = b""
            while chunk := f.read(1 << 20):
                if b"xgenProcedural" in tail + chunk:
                    return True
                tail = chunk[-16:]
    except OSError:
        pass
    return False


def _kick_env(env: dict | None, cmd=()) -> dict | None:
    """kick's environment; the XGen library paths are added only for an ASS that has an xgenProcedural, so
    every other reference render keeps the plain environment."""
    if not MAYA_XGEN_LIB.is_dir() or not _ass_uses_xgen(cmd):
        return env
    env = dict(os.environ if env is None else env)
    # A fallback path only: libraries kick finds in their usual place (Arnold's own OIIO, OCIO, USD) are
    # not replaced by Maya's; XGen's libraries (found by leaf name) load from Maya's XGen and MacOS folders.
    env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
        p for p in (str(MAYA_XGEN_LIB), str(MAYA_MACOS), env.get("DYLD_FALLBACK_LIBRARY_PATH", ""),
                    "/usr/local/lib", "/usr/lib") if p)
    env["DYLD_FALLBACK_FRAMEWORK_PATH"] = os.pathsep.join(
        p for p in (str(MAYA_FRAMEWORKS), env.get("DYLD_FALLBACK_FRAMEWORK_PATH", ""),
                    "/Library/Frameworks", "/System/Library/Frameworks") if p)
    if MTOA_PROCEDURALS.is_dir():
        env["ARNOLD_PLUGIN_PATH"] = os.pathsep.join(
            p for p in (str(MTOA_PROCEDURALS), env.get("ARNOLD_PLUGIN_PATH", "")) if p)
    return env


def _log_tail(log_path: Path, lines: int = 30) -> str:
    try:
        content = log_path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def run_kick(cmd, log_path: Path, cwd: Path, *, env: dict | None = None) -> None:
    env = _kick_env(env, cmd)
    extra = {"env": env} if env is not None else {}
    returncode, unlicensed = _kick(cmd, log_path, cwd, **extra)
    if unlicensed is not None:
        # One retry, for a licence or watermark failure only; the first log is kept next to the second.
        first_log = log_path.with_name(log_path.stem + ".licence-retry" + log_path.suffix)
        log_path.replace(first_log)
        print(f"[Moldavite] kick: Arnold licence or watermark failure ({unlicensed}); running kick again in "
              f"{LICENCE_RETRY_PAUSE_SEC:g} s (first log: {first_log})", flush=True)
        time.sleep(LICENCE_RETRY_PAUSE_SEC)
        returncode, unlicensed = _kick(cmd, log_path, cwd, **extra)
    if unlicensed is not None:
        tail = _log_tail(log_path, 30)
        detail = f"\n--- last 30 lines of {log_path} ---\n{tail}" if tail else ""
        raise RuntimeError(f"Arnold reference refresh rejected a watermark or licence failure: "
                           f"{unlicensed} (see {log_path}){detail}")
    if returncode:
        tail = _log_tail(log_path, 30)
        if tail:
            print(f"[Moldavite] kick failed (status {returncode}); last 30 lines of {log_path}:\n{tail}",
                  file=sys.stderr, flush=True)
        detail = f"\n--- last 30 lines of {log_path} ---\n{tail}" if tail else ""
        raise RuntimeError(f"Arnold reference refresh failed: kick exited with status {returncode} "
                           f"(see {log_path}){detail}")


def aa_samples(spp: int) -> int:
    return max(1, round(math.sqrt(spp)))


# MtoA export mask: Arnold's node types up to filters (255) plus the colour manager (AI_NODE_COLOR_MANAGER,
# 0x0800). Without the colour manager MtoA writes no image colour space and kick decodes every 8-bit image as
# sRGB, Raw masks included (a reflectivity mask read 0.03 / 0.45 instead of 0.2 / 0.7; 24 Nov 2026).
EXPORT_MASK = 255 | 0x0800
# Cycles renders in linear Rec.709; with the colour manager exported, kick renders in the scene's rendering space.
REFERENCE_RENDERING_SPACE = "scene-linear Rec.709-sRGB"


def use_reference_rendering_space(cmds) -> str:
    """Set Maya's rendering space to Cycles' (linear Rec.709) for the export; return the previous one."""
    previous = cmds.colorManagementPrefs(q=True, renderingSpaceName=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName=REFERENCE_RENDERING_SPACE)
    if cmds.colorManagementPrefs(q=True, renderingSpaceName=True) != REFERENCE_RENDERING_SPACE:
        raise RuntimeError(f"Arnold references need a Maya rendering space of {REFERENCE_RENDERING_SPACE}")
    return previous


def disable_autotx(cmds) -> None:
    plug = "defaultArnoldRenderOptions.autotx"
    if not cmds.objExists(plug):
        raise RuntimeError(f"MtoA auto-tx cannot be disabled: missing {plug}")
    cmds.setAttr(plug, False)
    if cmds.getAttr(plug):
        raise RuntimeError(f"MtoA auto-tx is still enabled: {plug}")
    # Nor an existing .tx beside a texture: Moldavite's Cycles path writes plain maketx copies (no colour
    # conversion) there, and kick read those raw, so an sRGB texture looked linear in Arnold
    # (Cycles / Arnold 0.71 on textured cards, 24 Nov 2026).
    existing = "defaultArnoldRenderOptions.use_existing_tiled_textures"
    if cmds.objExists(existing):
        cmds.setAttr(existing, False)


def replace_with_arnold_dome(cmds, shape: str, *, camera_enabled: bool = True) -> dict:
    """Replace a Moldavite dome shape in place, retaining its transform and file connection."""
    from maya_usd_lights import camera_visibility, light_group, read_maya_light

    attrs = read_maya_light(cmds, shape, "ambientLight")
    file_node = attrs["texture_node"]
    transform, = cmds.listRelatives(shape, parent=True, fullPath=True)
    group = light_group(cmds, shape, transform)
    source = cmds.connectionInfo(f"{shape}.color", sourceFromDestination=True) or f"{file_node}.outColor"
    dome = cmds.createNode("aiSkyDomeLight", name=f"{shape.rsplit('|', 1)[-1]}Arnold", parent=transform)
    dome = cmds.ls(dome, long=True)[0]
    visible, _ = camera_visibility("ambientLight", attrs, camera_enabled)
    intensity, exposure = attrs.get("intensity", 1.0), attrs.get("exposure", 0.0)
    for attr, value in (("intensity", intensity), ("aiExposure", exposure), ("camera", float(visible)),
                        ("visibility", cmds.getAttr(f"{shape}.visibility"))):
        cmds.setAttr(f"{dome}.{attr}", value)
    cmds.connectAttr(source, f"{dome}.color", force=True)
    if group:
        cmds.addAttr(dome, longName="silicaLightGroup", dataType="string")
        cmds.setAttr(f"{dome}.silicaLightGroup", group, type="string")
        cmds.setAttr(f"{dome}.aiAov", group, type="string")
    cmds.delete(shape)
    return {"shape": dome, "transform": transform, "file_node": file_node, "texture": attrs["texture"],
            "intensity": intensity, "exposure_stops": exposure, "camera_visible": visible, "light_group": group,
            "world_matrix": cmds.xform(transform, q=True, ws=True, matrix=True),
            "texture_color_space": cmds.getAttr(f"{file_node}.colorSpace"),
            "cycles_texture_warnings": attrs.get("texture_warnings", [])}


_OCIO_MANAGER_RE = re.compile(r"(?m)^color_manager_ocio\s*\{([^}]*)\}")
_COLOR_SPACE_LINEAR_RE = re.compile(r'(?m)^\s*color_space_linear\s+"([^"]*)"')


def check_ass_color_manager(ass_text: str, expected_linear: str) -> None:
    """Verify that an exported ASS contains a color_manager_ocio node with color_space_linear == expected_linear."""
    managers = list(_OCIO_MANAGER_RE.finditer(ass_text))
    if not managers:
        raise RuntimeError(
            f"Exported ASS has no color_manager_ocio node (expected color_space_linear {expected_linear!r})"
        )
    found = []
    for match in managers:
        linear = _COLOR_SPACE_LINEAR_RE.search(match.group(1))
        if linear and linear.group(1) == expected_linear:
            return
        found.append(linear.group(1) if linear else None)
    raise RuntimeError(
        f"Exported ASS color_manager_ocio has color_space_linear {found!r}, expected {expected_linear!r}"
    )


def render_ass(kick, ass: Path, output: Path, width: int, height: int, aa: int, *,
               clear_ocio: bool = False, plugin_path: Path | None = None) -> None:
    """Render a beauty EXR from an exported ASS with the same licence check as reference refreshes."""
    cmd = [str(kick), "-dw", "-dp"]
    # Pass -l before -i so Arnold loads custom procedurals (e.g. Bifrost) before parsing the ASS.
    if plugin_path is not None:
        cmd.extend(["-l", str(plugin_path)])
    cmd.extend(["-i", str(ass), "-o", str(output),
                "-r", str(width), str(height), "-as", str(aa), "-v", "2"])
    env: dict[str, str] | None = None
    if clear_ocio or plugin_path is not None:
        env = dict(os.environ)
        if clear_ocio:
            env.pop("OCIO", None)
        if plugin_path is not None:
            # Unset mayapy's DYLD_LIBRARY_PATH so Bifrost's arnold procedural loads its own dylibs
            # cleanly (matches reference/bifrost-probe/runall.sh).
            env.pop("DYLD_LIBRARY_PATH", None)
    run_kick(cmd, output.with_suffix(".kick.log"), output.parent, env=env)


def export_and_render_ass(cmds, camera_shape, root: Path, *, width, height, aa, kick,
               ass_name="arnold.ass", diffuse_depth=None, specular_depth=None,
               transmission_depth=None, total_depth=None, light_links=False, shadow_links=False,
               keep_rendering_space: bool | None = None) -> Path:
    """Export the current Maya scene with MtoA and render its camera with licensed kick (auto-tx off,
    the bounce depths given). light_links and shadow_links are arnoldExportAss's -lightLinks / -shadowLinks
    modes (unsigned ints, not switches): light 0 none, 1 Maya light links; shadow 0 none, 1 follows light
    linking, 2 Maya shadow links (measured 26 Nov 2026: True exported as 1).
    When keep_rendering_space is True (or SILICA_ARNOLD_KEEP_RENDERING_SPACE=1), keep Maya's active
    rendering space instead of forcing Rec.709, check color_manager_ocio in the exported ASS, and
    run kick with OCIO removed from its environment."""
    import mtoa.core

    keep_space = keep_rendering_space_requested() if keep_rendering_space is None else bool(keep_rendering_space)
    mtoa.core.createOptions()
    disable_autotx(cmds)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
    for attr, depth in (("GIDiffuseDepth", diffuse_depth), ("GISpecularDepth", specular_depth),
                        ("GITransmissionDepth", transmission_depth), ("GITotalDepth", total_depth)):
        if depth is not None:
            cmds.setAttr(f"defaultArnoldRenderOptions.{attr}", depth)
    cmds.setAttr("defaultResolution.width", width)
    cmds.setAttr("defaultResolution.height", height)
    cmds.setAttr("defaultResolution.deviceAspectRatio", width / height)
    cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")
    ass, exr = root / ass_name, root / "arnold.exr"
    if keep_space:
        rendering_space = cmds.colorManagementPrefs(q=True, renderingSpaceName=True)
        cmds.arnoldExportAss(f=str(ass), cam=camera_shape, mask=EXPORT_MASK, asciiAss=True,
                             lightLinks=light_links, shadowLinks=shadow_links)
    else:
        previous = use_reference_rendering_space(cmds)
        try:
            cmds.arnoldExportAss(f=str(ass), cam=camera_shape, mask=EXPORT_MASK, asciiAss=True,
                                 lightLinks=light_links, shadowLinks=shadow_links)
        finally:
            cmds.colorManagementPrefs(edit=True, renderingSpaceName=previous)
    ass_text = re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text())
    ass.write_text(ass_text)
    if keep_space:
        check_ass_color_manager(ass_text, rendering_space)
        render_ass(kick, ass, exr, width, height, aa, clear_ocio=True)
    else:
        render_ass(kick, ass, exr, width, height, aa)
    return exr


def _refresh_command(test: str) -> str:
    return f"SILICA_ARNOLD_REFRESH=1 mayapy tests/{test}.py"


def refresh_metadata(test: str, kick, cmds, date: str) -> dict:
    output = subprocess.run([kick, "-av"], check=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True).stdout
    version = re.search(r"\bArnold\s+(\d+(?:\.\d+){3})\b", output, re.IGNORECASE)
    if version is None:
        version = re.search(r"^\s*(\d+(?:\.\d+){3})\b", output, re.MULTILINE)
    if version is None:
        raise RuntimeError(f"Could not read the Arnold version from kick -av: {output.strip()}")
    command = _refresh_command(test)
    if sys.argv[1:]:
        command += " " + shlex.join(sys.argv[1:])
    meta = {"kick_version": version[1], "date": date, "command": command}
    try:
        mtoa_version = cmds.pluginInfo("mtoa", q=True, version=True)
    except RuntimeError:
        mtoa_version = None
    if mtoa_version:
        meta["mtoa_version"] = mtoa_version
    return meta


def _read() -> dict:
    try:
        return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def load(test: str, *, required_cases=(), refresh_script: str | None = None) -> dict:
    cases = _read().get(test, {}).get("cases", {})
    missing = sorted(set(required_cases).difference(cases))
    if not cases or missing:
        detail = f" (missing cases: {', '.join(missing)})" if missing else ""
        raise RuntimeError(f"Missing Arnold reference for {test} in {REFERENCE_PATH}{detail}. "
                           f"Refresh with: {_refresh_command(refresh_script or test)}")
    return cases


def store(test: str, cases: dict, meta: dict) -> None:
    # Lock the directory across the read/merge/replace so simultaneous refreshes retain both entries.
    directory = os.open(REFERENCE_PATH.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        references = _read()
        references[test] = {"meta": meta, "cases": cases}
        with TemporaryDirectory(dir=REFERENCE_PATH.parent) as temp:
            staged = Path(temp) / REFERENCE_PATH.name
            staged.write_text(json.dumps(references, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            staged.replace(REFERENCE_PATH)
    finally:
        os.close(directory)
