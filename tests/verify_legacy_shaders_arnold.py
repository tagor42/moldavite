"""Verify the legacy shader cards with mayapy and licensed Arnold kick.

SILICA_ARNOLD_REFRESH=1 records Arnold's original-card measurements and prints
the Cycles/Arnold ratios for calibration. Subsequent runs load the stored values.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "maya_scripts")]

import arnold_reference
from verify_cycles_final_frame import read
from verify_materials_convert import file_texture, surface

ARNOLD_TEST = "legacy_shaders_arnold"
SLOT, HEIGHT, SPP, SEED = 128, 128, 128, 17
WIDTH, ARNOLD_AA = 5 * SLOT, 12
REC709 = (0.2126, 0.7152, 0.0722)
CARDS = (
    ("phong_half", "phong", {"specularColor": (.5, .5, .5)}),
    ("phong_white", "phong", {"specularColor": (1., 1., 1.)}),
    ("blinn", "blinn", {}),
    ("lambert_diffuse_08", "lambert", {"diffuse": .8}),
    ("lambert_diffuse_10", "lambert", {"diffuse": 1.}),
)
TEXTURED = "phong_textured"
SCENES = {
    "spheres": {label: i for i, (label, _, _) in enumerate(CARDS)},
    "textured": {TEXTURED: 2},
}
# Starting limits for measurement on a licensed host, expressed as distance from a ratio of 1.
CYCLES_LIMITS = {"mean": .03, "p99_5": .03}
# Standard Surface is judged against the original Maya shaders in kick.
# OpenPBR is report only because Arnold uses a coat-relative base specular IOR for it.
KICK_LIMITS = {"mean": .03, "p99_5": .05}
KICK_PIXEL_LIMIT = .05


def texture_fixture(path, dark=110, light=190):
    """An RGB TGA, dark left half and light right half. RGB only: with an alpha channel kick decodes
    sRGB after premultiplying and Cycles before, a texture difference outside the legacy mapping."""
    size = 32
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, size, size, 24, 0x20)
    row = bytes((dark,) * 3) * (size // 2) + bytes((light,) * 3) * (size // 2)
    path.write_bytes(header + row * size)
    return path


def build_scene(cmds, silica, scene, root):
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.currentTime(1, edit=True)
    g = silica.ensure_globals_node()
    for attr in ("exportAovs", "exportLightGroups", "adaptiveSampling", "enableDenoise",
                 "enableMotionBlur", "enableDof"):
        cmds.setAttr(f"{g}.{attr}", False)
    cmds.setAttr(f"{g}.transparentBackground", True)
    cmds.setAttr(f"{g}.lockSamplingPattern", True)
    cmds.setAttr(f"{g}.samplingSeed", SEED)
    cmds.setAttr(f"{g}.executionMode", 1)

    cam, camera_shape = cmds.camera(name="LegacyOracleCam")
    cmds.setAttr(f"{cam}.translateZ", 50.)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)  # Horizontal fit, with 10 scene units across at z=0.
    aperture_mm = 25.4 * cmds.getAttr(f"{camera_shape}.horizontalFilmAperture")
    cmds.setAttr(f"{camera_shape}.focalLength", aperture_mm * 5.)
    light = cmds.directionalLight(name="LegacyOracleKey", intensity=2.)
    light_transform, = cmds.listRelatives(light, parent=True)
    cmds.rotate(-12., 18., 0., light_transform)

    fixtures = CARDS if scene == "spheres" else ((TEXTURED, "phong", {}),)
    for label, kind, overrides in fixtures:
        index = SCENES[scene][label]
        mesh, = cmds.polySphere(name=f"{label}_card", radius=.78, sx=64, sy=48, constructionHistory=False)
        cmds.move((index - 2) * 2., 0., 0., mesh)
        shader, _ = surface(cmds, kind, f"{label}_mat", mesh)
        for attr, value in {"color": (.5, .5, .5), **overrides}.items():
            if isinstance(value, tuple):
                cmds.setAttr(f"{shader}.{attr}", *value, type="float3")
            else:
                cmds.setAttr(f"{shader}.{attr}", value)
        if label == TEXTURED:
            image = file_texture(cmds, "LegacyOracleImage", texture_fixture(root / "paint.tga"), "sRGB")
            mask = file_texture(cmds, "LegacyOracleMask", texture_fixture(root / "mask.tga", 51, 179), "Raw")
            cmds.connectAttr(f"{image}.outColor", f"{shader}.color")
            cmds.connectAttr(f"{image}.outColor", f"{shader}.specularColor")
            cmds.connectAttr(f"{mask}.outColorR", f"{shader}.reflectivity")
            # A grey reflected colour (as on the production FBX characters) so the coat does not
            # absorb the base completely where the mask is high.
            cmds.setAttr(f"{shader}.reflectedColor", .8, .8, .8, type="float3")
    return cam, camera_shape


def read_cards(oiiotool, path, scene):
    image = read(oiiotool, path, "R,G,B")
    assert image.shape == (HEIGHT, WIDTH, 3) and np.isfinite(image).all(), f"Invalid render: {path}"
    slots = np.split(image @ REC709, WIDTH // SLOT, axis=1)
    cards = {label: slots[index] for label, index in SCENES[scene].items()}
    for label, pixels in cards.items():
        assert pixels.mean() > .001, f"{label} rendered black in {path}"
    return cards


def metrics(cards):
    return {name: {"mean": float(pixels.mean()), "p99_5": float(np.percentile(pixels, 99.5))}
            for name, pixels in cards.items()}


def compare(label, actual, expected, limits):
    failures = []
    for name, stats in actual.items():
        for stat, limit in limits.items():
            ratio = stats[stat] / expected[name][stat]
            print(f"{label} {name} {stat} {ratio:.6f} ({stats[stat]:.6g} / {expected[name][stat]:.6g})")
            if abs(ratio - 1.) > limit:
                failures.append(f"{label} {name} {stat} ratio {ratio:.6f} exceeds 1 ± {limit:g}")
    return failures


def render_cycles(silica, camera, root):
    from cycles_render import render_cycles_exr

    path = render_cycles_exr(str(root / "cycles.exr"), width=WIDTH, height=HEIGHT, spp=SPP, camera=camera,
                             denoise_png=False, export_aovs=False, export_light_groups=False, adaptive=False,
                             exec_mode="vector", image_format="exr", keep_exr=True, write_aov_previews=False)
    state = silica._LAST_RENDER_STATE["cycles"]
    assert state["device"] == "CPU", state
    return Path(path)


def render_arnold(cmds, camera, root, oiiotool, kick, scene, depths):
    root.mkdir()
    path = arnold_reference.export_and_render_ass(cmds, camera, root, width=WIDTH, height=HEIGHT,
                                                  aa=ARNOLD_AA, kick=kick, **depths)
    return read_cards(oiiotool, path, scene)


def compare_conversion(label, converted, original):
    failures = compare(label, metrics(converted), metrics(original), KICK_LIMITS)
    for name, pixels in converted.items():
        error = float(np.abs(pixels - original[name]).mean() / original[name].mean())
        message = f"{label} {name} relative mean absolute pixel luminance error {error:.6f}"
        print(message)
        if error > KICK_PIXEL_LIMIT:
            failures.append(f"{message} exceeds {KICK_PIXEL_LIMIT:g}")
    return failures


def verify(cmds, silica, root, kick, refresh, reference):
    from silica_materials_convert import convert_legacy_materials
    from verify_cycles_golden import arnold_depths

    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    failures, measured, depths_by_scene = [], {}, {}
    for scene in SCENES:
        folder = root / scene
        folder.mkdir()
        cam, shape = build_scene(cmds, silica, scene, folder)
        cycles = metrics(read_cards(oiiotool, render_cycles(silica, cam, folder), scene))
        if kick:
            depths = depths_by_scene[scene] = arnold_depths(silica)
            original = render_arnold(cmds, shape, folder / "original", oiiotool, kick, scene, depths)
            measured.update(metrics(original))

            cmds.select([f"{label}_mat" for label in original], replace=True)
            report = convert_legacy_materials(cmds=cmds, print_lines=False)
            assert report["converted"] == len(original), report
            assert all(cmds.nodeType(entry["new_shader"]) == "standardSurface" for entry in report["materials"]), report
            standard = render_arnold(cmds, shape, folder / "standard", oiiotool, kick, scene, depths)
            failures.extend(compare_conversion("Standard Surface/legacy kick", standard, original))

            # Rebuild the original assignments before measuring the OpenPBR Phongs.
            _, shape = build_scene(cmds, silica, scene, folder)
            phongs = [label for label in original if label.startswith("phong_")]
            cmds.select([f"{label}_mat" for label in phongs], replace=True)
            report = convert_legacy_materials("openPBRSurface", cmds=cmds, print_lines=False)
            assert report["converted"] == len(phongs), report
            openpbr = render_arnold(cmds, shape, folder / "openpbr", oiiotool, kick, scene, depths)
            compare_conversion("OpenPBR/legacy kick (report only)", {label: openpbr[label] for label in phongs}, original)

        cross = compare("Cycles/Arnold", cycles, measured if refresh else reference, CYCLES_LIMITS)
        if not refresh:
            failures.extend(cross)

    if refresh:
        meta = arnold_reference.refresh_metadata(Path(__file__).stem, kick, cmds, date.today().isoformat())
        arnold_reference.store(ARNOLD_TEST, measured, {**meta, "size": [WIDTH, HEIGHT], "arnold_aa": ARNOLD_AA,
                                                       "arnold_depths": depths_by_scene})
        print(f"Stored {ARNOLD_TEST} in {arnold_reference.REFERENCE_PATH}")
    assert not failures, "Legacy shader look checks failed:\n  " + "\n  ".join(failures)
    print("PASS legacy shader cards" if not refresh else "Measured legacy shader cards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK") or shutil.which("kick")
                        or "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
    parser.add_argument("--keep", type=Path, help="parent directory for retained ASS and EXR files")
    # run-all-tests.zsh passes the script name as the first arg to runpy.run_path.
    if sys.argv[1:2] == [__file__]:
        del sys.argv[1]
    args = parser.parse_args()
    kick = shutil.which(args.kick)
    refresh = arnold_reference.refresh_requested()
    if kick:
        kick = str(Path(kick).resolve())
    elif refresh:
        parser.error(f"Arnold reference refresh requires licensed kick ({args.kick})")
    else:
        print(f"SKIP live Standard Surface and OpenPBR comparisons (kick unavailable: {args.kick})")
    required = tuple(label for scene in SCENES.values() for label in scene)
    reference = {} if refresh else arnold_reference.load(ARNOLD_TEST, required_cases=required,
                                                          refresh_script=Path(__file__).stem)

    with ExitStack() as stack:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="silica-legacy-shaders-", dir=args.keep)).resolve()
            print(f"Legacy shader verification files: {root}")
        else:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-legacy-shaders-")))
        os.environ["MAYA_APP_DIR"] = str(root / "prefs")
        import maya.standalone

        maya.standalone.initialize(name="python")
        stack.callback(maya.standalone.uninitialize)
        from maya import cmds
        import silica_maya as silica

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)
        (root / "workspace.mel").write_text('workspace -fr "sourceImages" "sourceimages";\n')
        cmds.workspace(str(root), openWorkspace=True)
        verify(cmds, silica, root, kick, refresh, reference)


if __name__ == "__main__":
    main()
