"""Compare three Maya light links in a CPU Cycles render with a licensed Arnold reference.

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_light_linking.py.
The normal run reads that reference without invoking kick.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
from verify_cycles_final_frame import read

REFERENCE = Path(__file__).stem
WIDTH, HEIGHT, SPP, ARNOLD_AA = 144, 88, 32, 5
CAMERA_WIDTH = 6.6
OBJECT_X = {"A": -2.0, "B": 0.0, "C": 2.0}
CHANNELS = {"A": 0, "B": 0, "C": 1}


def build_scene(cmds):
    import mtoa.core

    cmds.file(new=True, force=True)
    mtoa.core.createOptions()
    options = "defaultArnoldRenderOptions"
    cmds.setAttr(f"{options}.lightLinking", 1)
    cmds.setAttr(f"{options}.shadowLinking", 0)
    cmds.setAttr("lambert1.color", 0.7, 0.7, 0.7, type="double3")
    cmds.setAttr("lambert1.diffuse", 1.0)
    camera, camera_shape = cmds.camera(name="LinkCamera", orthographic=True, orthographicWidth=CAMERA_WIDTH)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)  # horizontal
    cmds.setAttr(f"{camera}.translateZ", 10)
    shapes = {}
    for name, x in OBJECT_X.items():
        obj = cmds.polyCube(name=name, width=1.3, height=1.3, depth=0.25)[0]
        cmds.setAttr(f"{obj}.translateX", x)
        shapes[name] = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]

    key = cmds.directionalLight(name="Key", intensity=1)
    fill = cmds.directionalLight(name="Fill", intensity=1)
    cmds.setAttr(f"{key}.color", 1, 0, 0, type="double3")
    cmds.setAttr(f"{fill}.color", 0, 1, 0, type="double3")
    # createNode leaves this bright blue light outside Maya's defaultLightSet.
    rim_transform = cmds.createNode("transform", name="Rim")
    rim = cmds.createNode("directionalLight", name="RimShape", parent=rim_transform)
    cmds.setAttr(f"{rim}.color", 0, 0, 1, type="double3")
    cmds.setAttr(f"{rim}.intensity", 4)
    assert not cmds.sets(rim_transform, isMember="defaultLightSet")
    cmds.lightlink(b=True, light=key, object=shapes["C"])
    for name in ("A", "B"):
        cmds.lightlink(b=True, light=fill, object=shapes[name])
    return camera, camera_shape, shapes, tuple(cmds.ls(light, long=True)[0] for light in (key, fill, rim))


def measure(oiiotool, exr):
    rgb = read(oiiotool, exr, "R,G,B")
    means = {}
    for name, x in OBJECT_X.items():
        column = round(WIDTH * (0.5 + x / CAMERA_WIDTH))
        region = rgb[HEIGHT // 2 - 5:HEIGHT // 2 + 5, column - 5:column + 5]
        means[name] = region.mean(axis=(0, 1)).tolist()
    return means


def check_regions(means):
    for name, channel in CHANNELS.items():
        rgb = means[name]
        assert np.isfinite(rgb).all() and rgb[channel] > 0.025, (name, rgb)
        leakage = max(abs(value) for index, value in enumerate(rgb) if index != channel)
        assert leakage < 0.015 * rgb[channel], (name, rgb)


def verify(cmds, root, args):
    import cycles_render
    import silica_maya
    from cycles_preview import CyclesPreviewSession
    from pxr import Sdf, Usd, UsdLux

    oiiotool = args.oiiotool or silica_maya._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    camera, camera_shape, shapes, (key, fill, rim) = build_scene(cmds)
    usd = root / "linked.usda"
    report = cycles_render.export_stage(cmds, usd, camera=camera, width=WIDTH, height=HEIGHT, spp=SPP)
    assert report["warnings"].get("scene", []) == [], report["warnings"]
    stage = Usd.Stage.Open(str(usd))
    lights = {entry["shape"]: entry["prim"] for entry in report["lights"]}
    receiver_paths = {name: Sdf.Path(cycles_render._usd_path_of(cmds, shape)) for name, shape in shapes.items()}
    for light, included in ((key, {"A", "B"}), (fill, {"C"}), (rim, set())):
        collection = UsdLux.LightAPI(stage.GetPrimAtPath(lights[light])).GetLightLinkCollectionAPI()
        assert collection.GetIncludeRootAttr().HasAuthoredValueOpinion(), lights[light]
        query = collection.ComputeMembershipQuery()
        hits = {name for name, path in receiver_paths.items() if query.IsPathIncluded(path)}
        assert hits == included, (light, hits, included)

    refresh = arnold_reference.refresh_requested()
    if refresh:
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, camera_shape, root, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1, light_links=True,
        )
        reference = measure(oiiotool, arnold_exr)
        check_regions(reference)
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, reference, {**meta, "width": WIDTH, "height": HEIGHT, "aa": ARNOLD_AA})
        print(f"Stored Arnold reference {reference}")
    else:
        reference = arnold_reference.load(REFERENCE, required_cases=OBJECT_X)
        check_regions(reference)

    install = cycles_render.require_install()
    # The light-linking kernel code (receiver sets, the light tree's indirect leaves) runs on both devices.
    for device in ("CPU", "METAL"):
        session = CyclesPreviewSession()
        try:
            def render(input_path, updated):
                exr = input_path.with_name(f"{input_path.stem}-{device.lower()}.exr")
                command = [str(install.driver), "--input", str(input_path), "--camera", report["camera"],
                           "--device", device, "--width", str(WIDTH), "--height", str(HEIGHT),
                           "--samples", str(SPP), "--max-bounces", "1", "--diffuse-bounces", "0",
                           "--adaptive-threshold", "0", "--output", f"beauty={exr}"]
                reply = session.render(command, install.env(), threading.Event(), assets=report["assets"])
                assert reply and reply.status == "ok" and reply.updated == updated, (reply, session.log_tail())
                return measure(oiiotool, exr)

            actual = render(usd, updated=False)
            check_regions(actual)
            for name in OBJECT_X:
                # Measured 24 Nov 2026: 0.2 % from Arnold; tolerance as the light calibration.
                np.testing.assert_allclose(actual[name], reference[name], rtol=0.03, atol=0.005, err_msg=name)
            print(f"PASS {device} Cycles receiver regions match Arnold {actual}")

            # B now sees Key and Fill. Rim's mask sorts between theirs in the distant-light leaf.
            # This also exercises changing collections on a kept driver scene.
            for light, targets in ((fill, ("B", "C")), (rim, ("A", "C"))):
                collection = UsdLux.LightAPI(stage.GetPrimAtPath(lights[light])).GetLightLinkCollectionAPI()
                collection.CreateIncludeRootAttr(False)
                collection.CreateExpansionRuleAttr(Usd.Tokens.explicitOnly)
                collection.CreateExcludesRel().SetTargets([])
                collection.CreateIncludesRel().SetTargets([receiver_paths[name] for name in targets])
            overlap_stage = root / "overlap.usda"
            assert stage.GetRootLayer().Export(str(overlap_stage))
            overlap = render(overlap_stage, updated=True)
            np.testing.assert_allclose(overlap["B"], [actual["B"][0], actual["C"][1], 0.0], rtol=0.12, atol=0.01)
            assert min(overlap["A"][2], overlap["C"][2]) > 0.025, overlap
            print(f"PASS {device} updated receiver sets with overlapping light masks {overlap}")
        finally:
            session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-light-links-") as scratch:
        root = args.keep or Path(scratch)
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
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
