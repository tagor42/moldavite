"""Unlit shaders (Maya surfaceShader and MtoA aiFlat) against licensed Arnold kick (mayapy).

Scene 1 ("swatches"): eight planes (four surfaceShader, four aiFlat) in four colours under one
area light, plus one surfaceShader with outTransparency 0.5 in front of a lit white lambert card.
Scene 2 ("indirect"): a large aiFlat wall facing a white lambert sphere (no other light) to
measure its indirect diffuse contribution on the side facing the wall.

  mayapy tests/verify_cycles_unlit.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_unlit.py [--keep DIR]

Skips (exit 0) without the Cycles driver or MtoA. Refresh mode also skips without kick.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "maya_scripts")]

import arnold_reference  # noqa: E402
from verify_cycles_final_frame import read  # noqa: E402

TEST = Path(__file__).stem
SWATCH_W, SWATCH_H = 500, 300  # 10 x 6 world units at 50 px/unit
INDIRECT_SIZE = 192            # 3 x 3 world units at 64 px/unit
SPP = 128
ARNOLD_AA = 8
SEED = 19

COLORS = (
    ("red_orange", (0.8, 0.2, 0.1)),
    ("green", (0.1, 0.6, 0.3)),
    ("blue", (0.2, 0.3, 0.9)),
    ("mid_grey", (0.5, 0.5, 0.5)),
)
TRANSPARENT_COLOR = (0.2, 0.3, 0.9)
TRANSPARENT_AMOUNT = (0.5, 0.5, 0.5)
WALL_COLOR = (0.8, 0.4, 0.2)

UNLIT_ABS_LIMIT = 1e-3
LOOSE_REL_LIMIT = 0.05

UNLIT_CASES = tuple(f"{prefix}_{name}" for prefix in ("surface", "aiflat") for name, _ in COLORS)
TRANSPARENT_CASE = "surface_transparent_05"
INDIRECT_CASE = "indirect_sphere_wall_side"
REQUIRED_CASES = (*UNLIT_CASES, TRANSPARENT_CASE, INDIRECT_CASE)


def _configure_globals(cmds, silica) -> None:
    g = silica.ensure_globals_node()
    for attr in ("exportAovs", "exportLightGroups", "adaptiveSampling", "enableDenoise",
                 "enableMotionBlur", "enableDof"):
        if cmds.attributeQuery(attr, node=g, exists=True):
            cmds.setAttr(f"{g}.{attr}", False)
    cmds.setAttr(f"{g}.transparentBackground", True)
    cmds.setAttr(f"{g}.lockSamplingPattern", True)
    cmds.setAttr(f"{g}.samplingSeed", SEED)
    cmds.setAttr(f"{g}.maxDepth", 4)
    cmds.setAttr(f"{g}.maxDiffuseDepth", 2)
    cmds.setAttr(f"{g}.executionMode", 1)  # CPU for deterministic comparison


def _assign_shader(cmds, kind: str, name: str, mesh: str) -> tuple[str, str]:
    shader = cmds.shadingNode(kind, asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(mesh, edit=True, forceElement=sg)
    return shader, sg


def _ortho_camera(cmds, name: str, ortho_width: float, z: float) -> tuple[str, str]:
    cam, shape = cmds.camera(name=name)
    cmds.setAttr(f"{shape}.orthographic", True)
    cmds.setAttr(f"{shape}.orthographicWidth", ortho_width)
    cmds.setAttr(f"{shape}.filmFit", 1)  # Horizontal
    cmds.setAttr(f"{shape}.farClipPlane", 1000.0)
    cmds.move(0.0, 0.0, z, cam)
    return cam, shape


def _patch_box(world_x: float, world_y: float, half_px: int = 15) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) in the 500x300 top-down swatches image."""
    cx = round((world_x + 5.0) * 50.0)
    cy = round((3.0 - world_y) * 50.0)
    return cx - half_px, cy - half_px, cx + half_px, cy + half_px


def build_swatches_scene(cmds, silica) -> tuple[str, str, dict[str, tuple[int, int, int, int]]]:
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.currentTime(1, edit=True)
    _configure_globals(cmds, silica)

    cam, cam_shape = _ortho_camera(cmds, "UnlitSwatchesCam", 10.0, 20.0)
    # shadingNode(asLight=True) returns the transform.
    light_xform = cmds.shadingNode("areaLight", asLight=True, name="UnlitAreaLight")
    light_shape = cmds.listRelatives(light_xform, shapes=True, fullPath=True)[0]
    cmds.move(0.0, 2.0, 8.0, light_xform)
    cmds.rotate(-14.0, 0.0, 0.0, light_xform)
    cmds.scale(3.0, 3.0, 1.0, light_xform)
    cmds.setAttr(f"{light_shape}.intensity", 4.0)

    boxes: dict[str, tuple[int, int, int, int]] = {}
    for row, (prefix, kind, attr, y) in enumerate((
        ("surface", "surfaceShader", "outColor", 1.2),
        ("aiflat", "aiFlat", "color", -1.2),
    )):
        for col, (label, rgb) in enumerate(COLORS):
            x = -4.0 + col * 2.0
            case = f"{prefix}_{label}"
            plane = cmds.polyPlane(name=case, width=1.5, height=1.5, sx=1, sy=1, constructionHistory=False)[0]
            cmds.rotate(90.0, 0.0, 0.0, plane)
            cmds.move(x, y, 0.0, plane)
            shader, _ = _assign_shader(cmds, kind, f"{case}_mat", plane)
            cmds.setAttr(f"{shader}.{attr}", *rgb, type="double3")
            boxes[case] = _patch_box(x, y)

    # Semi-transparent surfaceShader (outTransparency 0.5) in front of a lit white lambert card.
    card_x, card_y = 4.0, 0.0
    back = cmds.polyPlane(name="lit_white_card", width=1.5, height=1.5, sx=1, sy=1, constructionHistory=False)[0]
    cmds.rotate(90.0, 0.0, 0.0, back)
    cmds.move(card_x, card_y, -1.0, back)
    back_shader, _ = _assign_shader(cmds, "lambert", "lit_white_card_mat", back)
    cmds.setAttr(f"{back_shader}.color", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{back_shader}.diffuse", 1.0)

    front = cmds.polyPlane(name=TRANSPARENT_CASE, width=1.5, height=1.5, sx=1, sy=1, constructionHistory=False)[0]
    cmds.rotate(90.0, 0.0, 0.0, front)
    cmds.move(card_x, card_y, 0.0, front)
    front_shader, _ = _assign_shader(cmds, "surfaceShader", f"{TRANSPARENT_CASE}_mat", front)
    cmds.setAttr(f"{front_shader}.outColor", *TRANSPARENT_COLOR, type="double3")
    cmds.setAttr(f"{front_shader}.outTransparency", *TRANSPARENT_AMOUNT, type="double3")
    boxes[TRANSPARENT_CASE] = _patch_box(card_x, card_y)

    cmds.select(clear=True)
    return cam, cam_shape, boxes


def build_indirect_scene(cmds, silica) -> tuple[str, str, tuple[int, int, int, int]]:
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.currentTime(1, edit=True)
    _configure_globals(cmds, silica)

    cam, cam_shape = _ortho_camera(cmds, "UnlitIndirectCam", 3.0, 10.0)
    # Zero-intensity light prevents any default/fallback lighting while contributing zero radiance.
    dummy = cmds.directionalLight(name="ZeroLight", intensity=0.0)
    cmds.rotate(-30.0, 0.0, 0.0, cmds.listRelatives(dummy, parent=True)[0])

    sphere = cmds.polySphere(name="indirect_sphere", radius=1.0, sx=48, sy=32, constructionHistory=False)[0]
    sphere_shader, _ = _assign_shader(cmds, "lambert", "indirect_sphere_mat", sphere)
    cmds.setAttr(f"{sphere_shader}.color", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{sphere_shader}.diffuse", 1.0)

    # Large aiFlat wall at x = -2 facing +X (toward the sphere), outside the [-1.5, +1.5] camera view.
    wall = cmds.polyPlane(name="aiflat_wall", width=8.0, height=8.0, sx=1, sy=1, constructionHistory=False)[0]
    cmds.rotate(0.0, 0.0, -90.0, wall)
    cmds.move(-2.0, 0.0, 0.0, wall)
    wall_shader, _ = _assign_shader(cmds, "aiFlat", "aiflat_wall_mat", wall)
    cmds.setAttr(f"{wall_shader}.color", *WALL_COLOR, type="double3")

    # Left hemisphere of the sphere facing the wall: x in [-0.75, -0.20], y in [-0.25, +0.25].
    x0 = round((-0.75 + 1.5) * 64.0)
    x1 = round((-0.20 + 1.5) * 64.0)
    y0 = round((1.5 - 0.25) * 64.0)
    y1 = round((1.5 + 0.25) * 64.0)
    cmds.select(clear=True)
    return cam, cam_shape, (x0, y0, x1, y1)


def _mean_rgb(image: np.ndarray, box: tuple[int, int, int, int]) -> list[float]:
    x0, y0, x1, y1 = box
    patch = image[y0:y1, x0:x1, :3]
    assert patch.size > 0 and np.isfinite(patch).all(), (box, image.shape)
    return [float(v) for v in patch.mean(axis=(0, 1))]


def _render_cycles(silica, camera: str, path: Path, width: int, height: int, *, keep_usd: bool = False) -> tuple[Path, dict]:
    from cycles_render import render_cycles_exr

    out = render_cycles_exr(
        str(path), width=width, height=height, spp=SPP, camera=camera, denoise_png=False,
        export_aovs=False, export_light_groups=False, adaptive=False, exec_mode="vector",
        image_format="exr", keep_exr=True, keep_usd=keep_usd, write_aov_previews=False,
    )
    state = dict(silica._LAST_RENDER_STATE["cycles"])
    assert state["device"] == "CPU", state
    return Path(out), state


def _check_stage(usd_path: str, warnings: dict) -> None:
    from pxr import Usd, UsdShade

    assert not any("reduced Principled BSDF" in msg for items in warnings.values() for msg in items), warnings
    stage = Usd.Stage.Open(usd_path)
    checked = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        name = prim.GetName()
        if not name.startswith(("surface_", "aiflat_")):
            continue
        output = UsdShade.Material(prim).GetSurfaceOutput("cycles")
        assert output and output.HasConnectedSource(), name
        source = output.GetConnectedSources()[0][0].source
        terminal = UsdShade.Shader(source.GetPrim())
        assert terminal.GetInput("silica:emission_sampling").Get() == "none", name
        if name.startswith(TRANSPARENT_CASE):
            assert terminal.GetIdAttr().Get() == "cycles:mix_closure", name
        else:
            assert terminal.GetIdAttr().Get() == "cycles:emission", name
        checked += 1
    assert checked == len(UNLIT_CASES) + 1, checked


def verify(cmds, silica, root: Path, kick: str | None, refresh: bool, reference: dict) -> dict:
    from verify_cycles_golden import arnold_depths

    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"

    measured_cycles: dict[str, list[float]] = {}
    measured_arnold: dict[str, list[float]] = {}
    depths_by_scene: dict[str, dict] = {}

    # 1. Swatches + transparency scene
    swatch_dir = root / "swatches"
    swatch_dir.mkdir(parents=True, exist_ok=True)
    cam, cam_shape, boxes = build_swatches_scene(cmds, silica)
    cycles_exr, swatch_state = _render_cycles(silica, cam, swatch_dir / "cycles.exr", SWATCH_W, SWATCH_H, keep_usd=True)
    _check_stage(swatch_state["usd"], swatch_state["warnings"])
    cycles_img = read(oiiotool, cycles_exr, "R,G,B")
    for case, box in boxes.items():
        measured_cycles[case] = _mean_rgb(cycles_img, box)
    if refresh:
        depths = depths_by_scene["swatches"] = arnold_depths(silica)
        arnold_dir = swatch_dir / "arnold"
        arnold_dir.mkdir(parents=True, exist_ok=True)
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, arnold_dir, width=SWATCH_W, height=SWATCH_H, aa=ARNOLD_AA, kick=kick, **depths,
        )
        arnold_img = read(oiiotool, arnold_exr, "R,G,B")
        for case, box in boxes.items():
            measured_arnold[case] = _mean_rgb(arnold_img, box)

    # 2. Indirect wall -> white lambert sphere scene
    indirect_dir = root / "indirect"
    indirect_dir.mkdir(parents=True, exist_ok=True)
    cam, cam_shape, sphere_box = build_indirect_scene(cmds, silica)
    cycles_exr, _ = _render_cycles(silica, cam, indirect_dir / "cycles.exr", INDIRECT_SIZE, INDIRECT_SIZE)
    cycles_img = read(oiiotool, cycles_exr, "R,G,B")
    measured_cycles[INDIRECT_CASE] = _mean_rgb(cycles_img, sphere_box)
    if refresh:
        depths = depths_by_scene["indirect"] = arnold_depths(silica)
        arnold_dir = indirect_dir / "arnold"
        arnold_dir.mkdir(parents=True, exist_ok=True)
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, cam_shape, arnold_dir, width=INDIRECT_SIZE, height=INDIRECT_SIZE, aa=ARNOLD_AA, kick=kick, **depths,
        )
        arnold_img = read(oiiotool, arnold_exr, "R,G,B")
        measured_arnold[INDIRECT_CASE] = _mean_rgb(arnold_img, sphere_box)

    if refresh:
        meta = arnold_reference.refresh_metadata(TEST, kick, cmds, date.today().isoformat())
        arnold_reference.store(
            TEST, measured_arnold,
            {**meta, "swatches_size": [SWATCH_W, SWATCH_H], "indirect_size": [INDIRECT_SIZE, INDIRECT_SIZE],
             "arnold_aa": ARNOLD_AA, "arnold_depths": depths_by_scene},
        )
        reference = measured_arnold
        print(f"Stored {TEST} in {arnold_reference.REFERENCE_PATH}")

    failures = []
    for case in UNLIT_CASES:
        got, want = measured_cycles[case], reference[case]
        diff = max(abs(a - b) for a, b in zip(got, want))
        print(f"{case}: cycles={got} arnold={want} max_abs_diff={diff:.6f}")
        if diff > UNLIT_ABS_LIMIT:
            failures.append(f"{case}: max abs diff {diff:.6f} exceeds {UNLIT_ABS_LIMIT:g}")

    for case in (TRANSPARENT_CASE, INDIRECT_CASE):
        got, want = measured_cycles[case], reference[case]
        denom = max(max(abs(v) for v in want), 1e-6)
        rel = max(abs(a - b) for a, b in zip(got, want)) / denom
        print(f"{case}: cycles={got} arnold={want} rel_diff={rel:.6f}")
        if rel > LOOSE_REL_LIMIT:
            failures.append(f"{case}: rel diff {rel:.6f} exceeds {LOOSE_REL_LIMIT:g}")

    assert not failures, "Unlit shader checks failed:\n  " + "\n  ".join(failures)
    return {"cycles": measured_cycles, "arnold": reference,
            "mode": "Arnold reference refreshed" if refresh else "Arnold reference stored"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK") or shutil.which("kick")
                        or "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
    parser.add_argument("--keep", type=Path, help="parent directory for retained USD, ASS and EXR files")
    if sys.argv[1:2] == [__file__]:
        del sys.argv[1]
    args = parser.parse_args()

    import cycles_render

    if cycles_render.find_install() is None:
        print("SKIP Cycles unlit shaders: silica-cycles-render is not built")
        return
    refresh = arnold_reference.refresh_requested()
    kick = shutil.which(args.kick)
    if kick:
        kick = str(Path(kick).resolve())
    elif refresh:
        print(f"SKIP Cycles unlit shaders: Arnold reference refresh requires kick ({args.kick})")
        return

    reference = {} if refresh else arnold_reference.load(TEST, required_cases=REQUIRED_CASES, refresh_script=TEST)

    with ExitStack() as stack:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="silica-cycles-unlit-", dir=args.keep)).resolve()
            print(f"Unlit shader verification files: {root}")
        else:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-cycles-unlit-")))
        os.environ["MAYA_APP_DIR"] = str(root / "prefs")
        import maya.standalone

        maya.standalone.initialize(name="python")
        stack.callback(maya.standalone.uninitialize)
        from maya import cmds
        import silica_maya as silica

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        try:
            cmds.loadPlugin("mtoa", quiet=True)
        except RuntimeError:
            print("SKIP Cycles unlit shaders: MtoA does not load")
            return
        found = verify(cmds, silica, root, kick, refresh, reference)
        print(f"PASS Cycles unlit shaders ({found['mode']}) " + json.dumps(found["cycles"], default=lambda v: round(v, 5)))


if __name__ == "__main__":
    main()
