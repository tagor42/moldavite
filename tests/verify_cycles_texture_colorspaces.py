"""Verify every Maya file-texture input colour space against Arnold kick in ACEScg (mayapy).

Reads the active `file-io` colour spaces from Maya's OCIO config (or the bundled reference config
fallback), generates a high-contrast 4-patch test image in each encoding using `oiiotool` (covering
8-bit PNG, 16-bit PNG, and 32-bit float EXR sources), assigns one plane per colour space on an
unlit-like diffuse `openPBRSurface` under a nadir directional light in an ACEScg scene, and
compares Arnold kick (`SILICA_ARNOLD_KEEP_RENDERING_SPACE=1`) against Moldavite Cycles with OCIO on.

Tolerances (mean absolute difference over the 4 inset patch means per plane, per RGB channel):
  - Linear / matrix spaces: < 5e-4
  - Log / display / transfer-curve spaces: < 1e-3

  mayapy tests/verify_cycles_texture_colorspaces.py [--device CPU|METAL] [--keep DIR]
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
import silica_pipeline as pipeline

TEX_SIZE = 128
COLS = 5
PLANE, GAP = 1.0, 0.25
PIXELS_PER_UNIT = 64
PLANE_PX = int(round(PLANE * PIXELS_PER_UNIT))
GAP_PX = int(round(GAP * PIXELS_PER_UNIT))
PATCH = 6
SPP, ARNOLD_AA = 16, 4

LINEAR_TOL = 5e-4
LOG_DISPLAY_TOL = 1e-3

# Four high-contrast ACEScg patches (top-left, top-right, bottom-left, bottom-right).
# SDR patches stay comfortably positive in ACEScg and inside [0, 1] when encoded to 8-bit/display spaces.
SDR_PATCHES = (
    (0.70, 0.14, 0.10),  # saturated warm red
    (0.16, 0.68, 0.14),  # saturated green
    (0.10, 0.18, 0.72),  # deep blue
    (0.42, 0.40, 0.36),  # neutral midtone
)
# HDR patches include values > 1.0 in ACEScg so 16-bit log and float linear spaces verify
# that Cycles promotes integer log inputs to half/float before OCIO (no [0, 1] clipping).
HDR_PATCHES = (
    (1.45, 0.18, 0.12),
    (0.18, 1.30, 0.16),
    (0.12, 0.22, 1.25),
    (0.42, 0.40, 0.36),
)

_LINEAR_FAMILIES = frozenset({"scene-linear", "utility"})


def _unquote(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    return text


def parse_file_io_spaces(config_path: Path) -> list[dict[str, str]]:
    """Parse active `file-io` colour spaces from an OCIO v2 YAML config without external YAML libs.

    Returns a list of dicts with keys: name, section ('display_colorspaces' | 'colorspaces'),
    family, kind ('linear' | 'log_display').
    """
    text = config_path.read_text(encoding="utf-8")
    inactive: set[str] = set()
    match = re.search(r"(?m)^inactive_colorspaces\s*:\s*\[([^\]]*)\]", text)
    if match:
        for item in match.group(1).split(","):
            cleaned = _unquote(item)
            if cleaned:
                inactive.add(cleaned)

    entries: list[dict[str, str]] = []
    section: str | None = None
    current: dict | None = None

    def flush():
        if not current:
            return
        name = current.get("name", "")
        cats = current.get("categories", set())
        if name and "file-io" in cats and name not in inactive:
            family = current.get("family", "")
            is_linear = (
                current["section"] == "colorspaces"
                and (family.lower() in _LINEAR_FAMILIES or name.lower() == "raw")
            )
            entries.append({
                "name": name,
                "section": current["section"],
                "family": family,
                "kind": "linear" if is_linear else "log_display",
            })

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            flush()
            current = None
            if re.match(r"^(colorspaces|display_colorspaces)\s*:", line):
                section = line.split(":", 1)[0].strip()
            else:
                section = None
            continue
        if section not in ("colorspaces", "display_colorspaces"):
            continue
        if re.match(r"^\s*-\s*!<ColorSpace>", line):
            flush()
            current = {"section": section, "categories": set()}
            continue
        if current is None:
            continue
        m_name = re.match(r"^\s+name\s*:\s*(.+)$", line)
        if m_name:
            current["name"] = _unquote(m_name.group(1))
            continue
        m_fam = re.match(r"^\s+family\s*:\s*(.+)$", line)
        if m_fam:
            current["family"] = _unquote(m_fam.group(1))
            continue
        m_cat = re.match(r"^\s+categories\s*:\s*\[([^\]]*)\]", line)
        if m_cat:
            current["categories"] = {_unquote(c) for c in m_cat.group(1).split(",") if _unquote(c)}
            continue
    flush()
    return entries


def _encoding_spec(entry: dict[str, str]) -> tuple[str, str, bool]:
    """Return (extension, oiiotool_dtype, use_hdr_patches) covering 8-bit, 16-bit, and float."""
    family = entry["family"].lower()
    if entry["section"] == "colorspaces" and (family in _LINEAR_FAMILIES or entry["name"].lower() == "raw"):
        return ".exr", "float", entry["name"].lower() != "raw"
    if family == "log":
        return ".png", "uint16", True
    return ".png", "uint8", False


def _run_oiiotool(oiiotool: str, args: list[str]) -> None:
    env = os.environ.copy()
    env.pop("OCIO", None)
    subprocess.run([oiiotool, *args], env=env, check=True, capture_output=True)


def _write_base_mosaic(oiiotool: str, path: Path, patches: tuple[tuple[float, float, float], ...]) -> Path:
    half = TEX_SIZE // 2
    cmd: list[str] = []
    for r, g, b in patches:
        cmd += ["--pattern", f"constant:color={r},{g},{b}", f"{half}x{half}", "3"]
    cmd += ["--mosaic", "2x2", "-d", "float", "-o", str(path)]
    _run_oiiotool(oiiotool, cmd)
    return path


def generate_textures(oiiotool: str, config_path: Path, spaces: list[dict[str, str]],
                      out_dir: Path) -> dict[str, Path]:
    """Generate one encoded test image per Maya file-io colour space via oiiotool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sdr_base = _write_base_mosaic(oiiotool, out_dir / "_base_sdr_acescg.exr", SDR_PATCHES)
    hdr_base = _write_base_mosaic(oiiotool, out_dir / "_base_hdr_acescg.exr", HDR_PATCHES)

    textures: dict[str, Path] = {}
    for index, entry in enumerate(spaces):
        name = entry["name"]
        ext, dtype, use_hdr = _encoding_spec(entry)
        slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
        target = out_dir / f"{index:02d}_{slug}_{dtype}{ext}"
        source = hdr_base if use_hdr else sdr_base
        if name.lower() == "raw":
            _run_oiiotool(oiiotool, [str(source), "-d", dtype, "-o", str(target)])
        else:
            cmd = ["--colorconfig", str(config_path), str(source), "--colorconvert", "ACEScg", name]
            if dtype in ("uint8", "uint16"):
                cmd += ["--clamp:min=0:max=1"]
            cmd += ["-d", dtype, "-o", str(target)]
            _run_oiiotool(oiiotool, cmd)
        textures[name] = target
    return textures


def _layout(count: int) -> tuple[int, int, int, float, float]:
    rows = max(1, math.ceil(count / COLS))
    grid_w = COLS * PLANE + (COLS - 1) * GAP
    grid_h = rows * PLANE + (rows - 1) * GAP
    width = int(round(grid_w * PIXELS_PER_UNIT))
    height = int(round(grid_h * PIXELS_PER_UNIT))
    return rows, width, height, grid_w, grid_h


def build_scene(cmds, spaces: list[dict[str, str]], textures: dict[str, Path]):
    import mtoa.core

    rows, _w, _h, grid_w, grid_h = _layout(len(spaces))
    cmds.file(new=True, force=True)
    cmds.upAxis(axis="y")
    cmds.currentUnit(linear="cm")
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName="ACEScg")
    assert cmds.colorManagementPrefs(query=True, renderingSpaceName=True) == "ACEScg"

    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.lightLinking", 1)
    cmds.setAttr("defaultArnoldRenderOptions.shadowLinking", 2)

    cam, cam_shape = cmds.camera(name="Top", orthographic=True, orthographicWidth=grid_w)
    cam, cam_shape = cmds.ls(cam, long=True)[0], cmds.ls(cam_shape, long=True)[0]
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.setAttr(f"{cam}.translateY", 10)
    cmds.setAttr(f"{cam}.rotateX", -90)

    light = cmds.directionalLight(name="Down", intensity=1)
    transform = cmds.listRelatives(light, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{transform}.rotateX", -90)
    light = cmds.ls(light, long=True)[0]
    cmds.setAttr(f"{light}.color", 1, 1, 1, type="double3")
    cmds.setAttr(f"{light}.aiAngle", 0)
    cmds.setAttr(f"{light}.aiCastShadows", False)

    for index, entry in enumerate(spaces):
        col, row = index % COLS, index // COLS
        space = entry["name"]
        tag = f"cs_{index:02d}"
        plane = cmds.polyPlane(name=tag, width=PLANE, height=PLANE, subdivisionsX=1, subdivisionsY=1,
                               constructionHistory=False)[0]
        x = -grid_w / 2 + PLANE / 2 + col * (PLANE + GAP)
        z = -grid_h / 2 + PLANE / 2 + row * (PLANE + GAP)
        cmds.move(x, 0, z, plane)

        shader = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{tag}Mat")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{tag}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
        cmds.setAttr(f"{shader}.baseWeight", 1)
        cmds.setAttr(f"{shader}.specularWeight", 0)
        cmds.setAttr(f"{shader}.coatWeight", 0)
        cmds.setAttr(f"{shader}.baseDiffuseRoughness", 0)
        cmds.sets(plane, edit=True, forceElement=group)

        file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"{tag}File")
        cmds.setAttr(f"{file_node}.fileTextureName", str(textures[space]), type="string")
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
        cmds.setAttr(f"{file_node}.colorSpace", space, type="string")
        cmds.connectAttr(f"{file_node}.outColor", f"{shader}.baseColor", force=True)

    cmds.select(clear=True)
    return cam_shape


def measure(oiiotool: str, exr: Path, spaces: list[dict[str, str]]) -> dict:
    import numpy as np
    from verify_cycles_final_frame import read

    _rows, width, height, _gw, _gh = _layout(len(spaces))
    rgb = read(oiiotool, exr, "R,G,B")
    assert rgb.shape == (height, width, 3), (exr, rgb.shape)
    centres = (PLANE_PX // 4, (3 * PLANE_PX) // 4)
    half = PATCH // 2
    results = {}
    for index, entry in enumerate(spaces):
        col, row = index % COLS, index // COLS
        x0 = col * (PLANE_PX + GAP_PX)
        y0 = row * (PLANE_PX + GAP_PX)
        patches = []
        for cy in centres:
            for cx in centres:
                window = rgb[y0 + cy - half:y0 + cy + half, x0 + cx - half:x0 + cx + half]
                assert window.shape == (PATCH, PATCH, 3), (entry["name"], window.shape)
                patches.append(window.mean(axis=(0, 1)))
        arr = np.asarray(patches, dtype=np.float64)
        assert np.isfinite(arr).all(), entry["name"]
        results[entry["name"]] = arr
    return results


def verify(cmds, root: Path, args) -> None:
    import numpy as np
    import cycles_render

    install = cycles_render.find_install()
    if install is None:
        print("SKIP texture colour spaces: silica-cycles-render is not built")
        return
    oiiotool = args.oiiotool or pipeline.find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    if not Path(args.kick).is_file():
        print(f"SKIP texture colour spaces: kick not found at {args.kick}")
        return

    cmds.file(new=True, force=True)
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName="ACEScg")
    ocio_path, ocio_warn = cycles_render.resolve_maya_ocio_config(cmds)
    assert ocio_path and not ocio_warn, (ocio_path, ocio_warn)
    config_path = Path(ocio_path)
    spaces = parse_file_io_spaces(config_path)
    assert spaces, f"no file-io colour spaces parsed from {config_path}"

    dtypes_seen = {_encoding_spec(entry)[1] for entry in spaces}
    assert dtypes_seen == {"uint8", "uint16", "float"}, dtypes_seen

    textures = generate_textures(oiiotool, config_path, spaces, root / "textures")
    cam_shape = build_scene(cmds, spaces, textures)
    _rows, width, height, _gw, _gh = _layout(len(spaces))

    stage = root / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=cam_shape, width=width, height=height, spp=SPP)
    assert "color management" not in report["warnings"], report["warnings"]

    exr = root / f"cycles-{args.device.lower()}.exr"
    command = [
        str(install.driver), "--input", str(stage), "--camera", report["camera"],
        "--device", args.device, "--width", str(width), "--height", str(height),
        "--samples", str(SPP), "--max-bounces", "0", "--diffuse-bounces", "0",
        "--glossy-bounces", "0", "--transmission-bounces", "0", "--adaptive-threshold", "0",
        "--ocio-config", str(config_path), "--output", f"beauty={exr}",
    ]
    with exr.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)

    arnold_exr = arnold_reference.export_and_render_ass(
        cmds, cam_shape, root / "arnold", width=width, height=height, aa=ARNOLD_AA, kick=args.kick,
        diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
        light_links=cmds.getAttr("defaultArnoldRenderOptions.lightLinking"),
        shadow_links=cmds.getAttr("defaultArnoldRenderOptions.shadowLinking"),
        keep_rendering_space=True,
    )

    cycles_means = measure(oiiotool, exr, spaces)
    arnold_means = measure(oiiotool, arnold_exr, spaces)
    failures = []
    for entry in spaces:
        name = entry["name"]
        tol = LINEAR_TOL if entry["kind"] == "linear" else LOG_DISPLAY_TOL
        diff = np.abs(cycles_means[name] - arnold_means[name])
        mean_err = float(diff.mean())
        max_err = float(diff.max())
        dtype = _encoding_spec(entry)[1]
        print(f"{name} ({entry['kind']}, {dtype}): mean abs {mean_err:.6f} max abs {max_err:.6f} (tol {tol:g})")
        if mean_err >= tol:
            failures.append(f"{name}: mean abs {mean_err:.6f} >= {tol:g} (max {max_err:.6f})")
    if failures:
        raise AssertionError("OCIO texture colour spaces differ from kick:\n  " + "\n  ".join(failures))
    print(f"PASS all {len(spaces)} Maya file-io colour spaces vs Arnold kick in ACEScg ({args.device})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, textures, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-texture-colorspaces-") as scratch:
        root = (args.keep or Path(scratch)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(scratch) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            verify(cmds, root, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
