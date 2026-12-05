"""Measure colour-attribute handling in ACEScg with Arnold (kick) and Moldavite (mayapy).

Tests the key assumption that Maya stores colour attribute values (shader swatches, light colours)
in the rendering space and MtoA exports them verbatim, by rendering unlit constant-colour planes
(surfaceShader and aiFlat when MtoA is loaded) plus one white lambert plane lit by a coloured Maya
area light under rendering space ACEScg.

Usage:
  mayapy tests/measure_color_space_swatches.py [--device CPU|METAL] [--spp 64] [--keep DIR]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TARGET_RENDERING_SPACE = "ACEScg"
REC709_SPACE = "scene-linear Rec.709-sRGB"

SWATCHES = (
    ("red_orange", (0.8, 0.2, 0.1)),
    ("green", (0.1, 0.6, 0.3)),
    ("blue", (0.2, 0.3, 0.9)),
    ("mid_grey", (0.5, 0.5, 0.5)),
    ("white", (1.0, 1.0, 1.0)),
)
AREA_LIGHT_COLOR = (1.0, 0.5, 0.2)

# Fallback matrices from Maya's default OCIO config (Maya2022-default-config.ocio):
# to_reference transforms into ACES2065-1 (AP0).
_AP1_TO_AP0 = np.array([
    [0.695452241357, 0.140678696470, 0.163869062172],
    [0.044794563372, 0.859671118456, 0.095534318172],
    [-0.005525882558, 0.004025210306, 1.001500672252],
], dtype=np.float64)
_REC709_TO_AP0 = np.array([
    [0.439632981919, 0.382988698152, 0.177378319929],
    [0.089776442959, 0.813439428749, 0.096784128292],
    [0.017541170383, 0.111546553302, 0.870912276314],
], dtype=np.float64)

PLANE = 1.0
GAP = 0.25
PIXELS_PER_UNIT = 64
INSET = 16


def ap1_to_rec709_matrix(config_path: str | None = None) -> tuple[np.ndarray, str]:
    """Return the 3x3 AP1 (ACEScg) -> linear Rec.709 matrix and how it was obtained."""
    try:
        import PyOpenColorIO as ocio

        config = (ocio.Config.CreateFromFile(config_path)
                  if config_path and Path(config_path).is_file()
                  else ocio.GetCurrentConfig())
        proc = config.getProcessor(TARGET_RENDERING_SPACE, REC709_SPACE).getDefaultCPUProcessor()
        cols = []
        for basis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            cols.append(proc.applyRGB(list(basis)))
        return np.array(cols, dtype=np.float64).T, f"PyOpenColorIO ({config_path or 'current config'})"
    except Exception:
        matrix = np.linalg.solve(_REC709_TO_AP0, _AP1_TO_AP0)
        return matrix, "config to_reference matrices (fallback)"


def _layout(count: int) -> tuple[int, int, float, float, int, int]:
    cols = min(5, count)
    rows = (count + cols - 1) // cols
    grid_w = cols * PLANE + (cols - 1) * GAP
    grid_h = rows * PLANE + (rows - 1) * GAP
    width = int(round(grid_w * PIXELS_PER_UNIT))
    height = int(round(grid_h * PIXELS_PER_UNIT))
    return cols, rows, grid_w, grid_h, width, height


def _plane_origin(col: int, row: int) -> tuple[int, int]:
    plane_px = int(round(PLANE * PIXELS_PER_UNIT))
    gap_px = int(round(GAP * PIXELS_PER_UNIT))
    return col * (plane_px + gap_px), row * (plane_px + gap_px)


def build_scene(cmds) -> tuple[str, list[dict], int, int]:
    """Build the orthographic swatch grid and the area-lit white lambert plane."""
    cmds.file(new=True, force=True)
    cmds.upAxis(axis="y")
    cmds.currentUnit(linear="cm")

    has_aiflat = "aiFlat" in set(cmds.allNodeTypes() or [])
    entries: list[dict] = []
    for label, rgb in SWATCHES:
        entries.append({"name": f"surface_{label}", "kind": "surfaceShader", "rgb": rgb, "lit": False})
    if has_aiflat:
        for label, rgb in SWATCHES:
            entries.append({"name": f"aiflat_{label}", "kind": "aiFlat", "rgb": rgb, "lit": False})
    entries.append({"name": "lit_lambert_area", "kind": "lambert+areaLight", "rgb": AREA_LIGHT_COLOR, "lit": True})

    cols, _rows, grid_w, grid_h, width, height = _layout(len(entries))

    cam, cam_shape = cmds.camera(name="SwatchCam", orthographic=True, orthographicWidth=grid_w)
    cam, cam_shape = cmds.ls(cam, long=True)[0], cmds.ls(cam_shape, long=True)[0]
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # horizontal
    cmds.setAttr(f"{cam}.translateY", 10.0)
    cmds.setAttr(f"{cam}.rotateX", -90.0)  # image up is world -Z

    for index, entry in enumerate(entries):
        col, row = index % cols, index // cols
        x = -grid_w / 2.0 + PLANE / 2.0 + col * (PLANE + GAP)
        z = -grid_h / 2.0 + PLANE / 2.0 + row * (PLANE + GAP)
        name = entry["name"]
        plane = cmds.polyPlane(name=name, width=PLANE, height=PLANE,
                               subdivisionsX=1, subdivisionsY=1, constructionHistory=False)[0]
        cmds.move(x, 0.0, z, plane)

        if entry["kind"] == "surfaceShader":
            shader = cmds.shadingNode("surfaceShader", asShader=True, name=f"{name}Mat")
            sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
            cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
            cmds.setAttr(f"{shader}.outColor", *entry["rgb"], type="double3")
            stored = tuple(float(v) for v in cmds.getAttr(f"{shader}.outColor")[0])
        elif entry["kind"] == "aiFlat":
            shader = cmds.shadingNode("aiFlat", asShader=True, name=f"{name}Mat")
            sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
            cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
            cmds.setAttr(f"{shader}.color", *entry["rgb"], type="double3")
            stored = tuple(float(v) for v in cmds.getAttr(f"{shader}.color")[0])
        else:
            shader = cmds.shadingNode("lambert", asShader=True, name=f"{name}Mat")
            sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
            cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
            cmds.setAttr(f"{shader}.color", 1.0, 1.0, 1.0, type="double3")
            cmds.setAttr(f"{shader}.diffuse", 1.0)
            cmds.setAttr(f"{shader}.ambientColor", 0.0, 0.0, 0.0, type="double3")
            light_shape = cmds.shadingNode("areaLight", asLight=True, name="SwatchAreaLight")
            light_tr = (cmds.listRelatives(light_shape, parent=True, fullPath=True)[0]
                        if cmds.nodeType(light_shape) == "areaLight" else light_shape)
            light_shape = cmds.listRelatives(light_tr, shapes=True, fullPath=True)[0]
            cmds.move(x, 2.0, z, light_tr)
            cmds.rotate(-90.0, 0.0, 0.0, light_tr)
            cmds.setAttr(f"{light_shape}.color", *entry["rgb"], type="double3")
            cmds.setAttr(f"{light_shape}.intensity", 12.0)
            stored = tuple(float(v) for v in cmds.getAttr(f"{light_shape}.color")[0])

        cmds.sets(plane, edit=True, forceElement=sg)
        entry["col"] = col
        entry["row"] = row
        entry["stored"] = stored

    cmds.select(clear=True)
    return cam_shape, entries, width, height


def patch_means(oiiotool: str, exr: Path, entries: list[dict], width: int, height: int) -> dict[str, np.ndarray]:
    rgb = read(oiiotool, exr, "R,G,B")
    if rgb.shape != (height, width, 3):
        raise RuntimeError(f"Unexpected EXR shape {rgb.shape} for {exr}, expected {(height, width, 3)}")
    if not np.isfinite(rgb).all():
        raise RuntimeError(f"Non-finite pixels in {exr}")
    plane_px = int(round(PLANE * PIXELS_PER_UNIT))
    means: dict[str, np.ndarray] = {}
    for entry in entries:
        x0, y0 = _plane_origin(entry["col"], entry["row"])
        patch = rgb[y0 + INSET:y0 + plane_px - INSET, x0 + INSET:x0 + plane_px - INSET]
        means[entry["name"]] = patch.mean(axis=(0, 1))
    return means


def _fmt_rgb(rgb) -> str:
    return f"({rgb[0]:7.4f}, {rgb[1]:7.4f}, {rgb[2]:7.4f})"


def _norm_rgb(rgb: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(rgb)))
    return rgb / peak if peak > 1e-8 else rgb


def run(cmds, root: Path, args) -> None:
    import silica_maya

    oiiotool = args.oiiotool or silica_maya._find_tool("oiiotool")
    if not oiiotool:
        raise RuntimeError("oiiotool not found")

    prev_enabled = cmds.colorManagementPrefs(q=True, cmEnabled=True)
    prev_space = cmds.colorManagementPrefs(q=True, renderingSpaceName=True)
    try:
        cmds.colorManagementPrefs(edit=True, cmEnabled=True)
        cmds.colorManagementPrefs(edit=True, renderingSpaceName=TARGET_RENDERING_SPACE)
        active_space = cmds.colorManagementPrefs(q=True, renderingSpaceName=True)
        config_path = cmds.colorManagementPrefs(q=True, configFilePath=True)
        if active_space != TARGET_RENDERING_SPACE:
            raise RuntimeError(f"Could not set rendering space to {TARGET_RENDERING_SPACE} (got {active_space!r})")

        ap1_to_709, matrix_source = ap1_to_rec709_matrix(config_path)
        rec709_to_ap1 = np.linalg.inv(ap1_to_709)

        cam_shape, entries, width, height = build_scene(cmds)
        cam_tr = (cmds.listRelatives(cam_shape, parent=True, fullPath=True) or [cam_shape])[0]

        # 1. Kick render in ACEScg mode (Part 0)
        kick_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, root, width=width, height=height,
            aa=arnold_reference.aa_samples(args.spp), kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
            keep_rendering_space=True,
        )

        # 2. Moldavite final-frame render (EXR, no denoise)
        g = silica_maya.ensure_globals_node()
        cmds.setAttr(f"{g}.adaptiveSampling", False)
        cmds.setAttr(f"{g}.transparentBackground", False)
        silica_exr = root / "silica.exr"
        silica_maya.render_frame(
            output_exr=str(silica_exr), width=width, height=height, spp=args.spp,
            camera=cam_tr, denoise_png=False, export_aovs=False, export_light_groups=False,
            image_format="exr", keep_exr=True, adaptive=False, exec_mode=args.device.lower(),
        )

        kick_means = patch_means(oiiotool, kick_exr, entries, width, height)
        silica_means = patch_means(oiiotool, silica_exr, entries, width, height)

        print(f"Rendering space: {active_space}")
        print(f"OCIO config:     {config_path}")
        print(f"AP1->Rec.709:    {matrix_source}")
        print(f"Image size:      {width}x{height}, spp={args.spp}, kick_aa={arnold_reference.aa_samples(args.spp)}")
        print()
        header = (f"{'Plane':<20} {'Shader':<18} {'Stored (getAttr)':<27} "
                  f"{'Kick RGB':<27} {'Moldavite RGB':<27} {'AP1->Rec709':<27}")
        print(header)
        print("-" * len(header))

        unlit_err_verbatim = 0.0
        unlit_err_ap1_to_709 = 0.0
        unlit_err_709_to_ap1 = 0.0

        for entry in entries:
            name = entry["name"]
            stored = np.array(entry["stored"], dtype=np.float64)
            k_rgb = kick_means[name]
            s_rgb = silica_means[name]
            conv = ap1_to_709 @ stored
            print(f"{name:<20} {entry['kind']:<18} {_fmt_rgb(stored):<27} "
                  f"{_fmt_rgb(k_rgb):<27} {_fmt_rgb(s_rgb):<27} {_fmt_rgb(conv):<27}")
            if not entry["lit"]:
                unlit_err_verbatim = max(unlit_err_verbatim, float(np.max(np.abs(k_rgb - stored))))
                unlit_err_ap1_to_709 = max(unlit_err_ap1_to_709, float(np.max(np.abs(k_rgb - conv))))
                unlit_err_709_to_ap1 = max(unlit_err_709_to_ap1,
                                           float(np.max(np.abs(k_rgb - (rec709_to_ap1 @ stored)))))
            else:
                print(f"  {'(normalized)':<37} {_fmt_rgb(_norm_rgb(stored)):<27} "
                      f"{_fmt_rgb(_norm_rgb(k_rgb)):<27} {_fmt_rgb(_norm_rgb(s_rgb)):<27} "
                      f"{_fmt_rgb(_norm_rgb(conv)):<27}")

        print()
        if unlit_err_verbatim < 1e-3:
            print(f"VERDICT: kick matches stored swatch values verbatim (max abs diff {unlit_err_verbatim:.6f}; "
                  f"Maya stores swatches in ACEScg and MtoA exports them verbatim).")
        elif unlit_err_709_to_ap1 < 1e-3:
            print(f"VERDICT: kick matches Rec.709->ACEScg converted swatch values "
                  f"(max abs diff {unlit_err_709_to_ap1:.6f}; verbatim diff {unlit_err_verbatim:.6f}).")
        elif unlit_err_ap1_to_709 < 1e-3:
            print(f"VERDICT: kick matches ACEScg->Rec.709 converted swatch values "
                  f"(max abs diff {unlit_err_ap1_to_709:.6f}; verbatim diff {unlit_err_verbatim:.6f}).")
        else:
            print(f"VERDICT: kick did not match any single model within 1e-3 "
                  f"(verbatim={unlit_err_verbatim:.6f}, rec709->ap1={unlit_err_709_to_ap1:.6f}, "
                  f"ap1->rec709={unlit_err_ap1_to_709:.6f}).")
    finally:
        cmds.colorManagementPrefs(edit=True, cmEnabled=prev_enabled)
        if prev_space:
            cmds.colorManagementPrefs(edit=True, renderingSpaceName=prev_space)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get(
        "SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--keep", type=Path, help="retain exported stages, .ass, EXRs and logs here")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-swatch-measure-") as scratch:
        root = (args.keep or Path(scratch)).resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(scratch) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            run(cmds, root, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
