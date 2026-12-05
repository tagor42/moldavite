"""Verify MayaUSD merge paths and compare Cycles with Arnold through a constrained camera.

Refresh with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_merge_paths.py.
Pass --keep to retain USD, ASS, EXRs and render logs.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
from verify_cycles_final_frame import read

REFERENCE = "verify_cycles_merge_paths"
CASE = "constrained-camera-and-compound-meshes"
WIDTH, HEIGHT, CAMERA_WIDTH, SPP, ARNOLD_AA = 432, 288, 18.0, 256, 5
# kick 7.5.4.0, 26 Nov 2026: Arnold's ratios are exact (0, 0.4, 0.5, 0.6, 1; shadows 1). Cycles picks one of the
# three lights per sample: at 64 spp and 5x5 pixels it was up to 0.023 off, so 256 spp and 9x9 pixels.
ARNOLD_ATOL = 0.03
CUBE_CENTERS = {"constrained": (-6.0, 1.6, -2.4), "parent": (-2.5, 1.6, -2.4),
                "child": (1.0, 1.6, -2.4), "with_light": (4.5, 1.6, -2.4)}
INSTANCE_CENTERS = {"left": (-5.0, 1.6, 2.5), "right": (2.5, 1.6, 2.5)}
SHADE_OFFSET = 2.5
BASE_COLOR, SHADE_COLOR, GROUND_COLOR = (0.35, 0.7, 0.7), (0.7, 0.42, 0.28), (0.7, 0.7, 0.7)


def build_scene(cmds):
    import mtoa.core

    cmds.file(new=True, force=True)
    cmds.upAxis(axis="y")
    cmds.currentUnit(linear="cm")
    cmds.colorManagementPrefs(edit=True, renderingSpaceName=arnold_reference.REFERENCE_RENDERING_SPACE)
    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.lightLinking", 1)
    cmds.setAttr("defaultArnoldRenderOptions.shadowLinking", 2)

    def lambert(name, color):
        shader = cmds.shadingNode("lambert", asShader=True, name=f"{name}Mat")
        cmds.setAttr(f"{shader}.color", *color, type="double3")
        cmds.setAttr(f"{shader}.diffuse", 1)
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
        cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
        return group

    def mesh_shape(transform):
        shape, = cmds.listRelatives(transform, shapes=True, type="mesh", noIntermediate=True, fullPath=True)
        return shape

    grey, base, shade = (lambert("Grey", GROUND_COLOR), lambert("Base", BASE_COLOR), lambert("Shade", SHADE_COLOR))

    def cube(name, center, material=grey):
        transform = cmds.polyCube(name=name, width=0.95, height=0.95, depth=0.95, constructionHistory=False)[0]
        cmds.move(*center, transform)
        cmds.sets(transform, edit=True, forceElement=material)
        return transform

    cam, cam_shape = cmds.camera(name="Cam", orthographic=True, orthographicWidth=CAMERA_WIDTH)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.setAttr(f"{cam}.translateY", 10)
    cmds.setAttr(f"{cam}.rotateX", -90)
    driver = cmds.spaceLocator(name="Driver")[0]
    cmds.parentConstraint(driver, cam, maintainOffset=True)
    cam_shape = cmds.ls(cam_shape, long=True)[0]

    ground = cmds.polyPlane(name="Ground", width=20, height=14, subdivisionsX=1, subdivisionsY=1)[0]
    cmds.sets(ground, edit=True, forceElement=grey)
    constrained = cube("Constrained", CUBE_CENTERS["constrained"])
    cmds.parentConstraint(driver, constrained, maintainOffset=True)
    cmds.setAttr(f"{mesh_shape(constrained)}.primaryVisibility", False)

    parent = cube("Parent", CUBE_CENTERS["parent"])
    child = cmds.parent(cube("Child", CUBE_CENTERS["child"]), parent)[0]
    with_light = cube("WithLight", CUBE_CENTERS["with_light"])
    child_light = cmds.pointLight(name="ChildPoint", intensity=0)
    child_light_transform, = cmds.listRelatives(child_light, parent=True, fullPath=True)
    cmds.parent(child_light_transform, with_light)

    source = cube("SrcLamp", (0, 0, 0), base)
    source_child = cmds.parent(cube("SrcLampShade", (SHADE_OFFSET, 0, 0), shade), source)[0]
    cmds.move(0, -20, 0, source)  # The source stays exported, below the ground.
    _, particles = cmds.particle(name="Spots", position=list(INSTANCE_CENTERS.values()))
    cmds.setAttr(f"{particles}.visibility", False)
    cmds.particleInstancer(particles, name="Crowd", addObject=True, object=[source], position="worldPosition")
    instancer, = cmds.ls(type="instancer", long=True)

    lights = {}
    for channel, (name, rot_y) in enumerate((("red", 0), ("green", 180), ("blue", 90))):
        color = tuple(float(axis == channel) for axis in range(3))
        light = cmds.directionalLight(name=f"{name.title()}Key", intensity=1)
        transform, = cmds.listRelatives(light, parent=True, fullPath=True)
        cmds.setAttr(f"{light}.color", *color, type="double3")
        cmds.setAttr(f"{light}.aiCastShadows", True)
        cmds.setAttr(f"{light}.aiAngle", 0)
        cmds.setAttr(f"{transform}.rotateX", -45)
        cmds.setAttr(f"{transform}.rotateY", rot_y)
        matrix = cmds.xform(transform, query=True, worldSpace=True, matrix=True)
        direction = -np.array(matrix[8:11])  # Local -Z is the direction of travel.
        lights[name] = (cmds.ls(light, long=True)[0], channel, direction)

    shapes = {name: mesh_shape(transform) for name, transform in
              (("ground", ground), ("constrained", constrained), ("parent", parent), ("child", child),
               ("with_light", with_light), ("base", source), ("shade", source_child))}
    cmds.lightlink(b=True, light=lights["red"][0], object=shapes["child"])
    cmds.lightlink(b=True, light=lights["green"][0], object=shapes["base"])
    return cam_shape, shapes, lights, instancer


def check_stage(cmds, stage_path, report, camera_shape, shapes, lights, instancer):
    import cycles_render
    from pxr import Usd, UsdGeom, UsdLux, UsdShade

    stage = Usd.Stage.Open(str(stage_path))
    expected = {"ground": "/Ground", "constrained": "/Constrained/ConstrainedShape",
                "parent": "/Parent/ParentShape", "child": "/Parent/Child", "with_light": "/WithLight",
                "base": "/SrcLamp/SrcLampShape", "shade": "/SrcLamp/SrcLampShade"}
    paths = {name: cycles_render._usd_path_of(cmds, shape) for name, shape in shapes.items()}
    assert paths == expected, (paths, expected)
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        path = cycles_render._usd_path_of(cmds, shape)
        assert UsdGeom.Mesh.Get(stage, path), (shape, path)
    camera_path = cycles_render._usd_path_of(cmds, camera_shape)
    # The constrained transform keeps its own prim: the camera is /<transform>/<shape> (Maya names it Cam1).
    expected_camera = camera_shape.replace("|", "/")
    assert expected_camera.count("/") == 2, expected_camera
    assert camera_path == report["camera"] == expected_camera, (camera_path, report["camera"], expected_camera)
    assert UsdGeom.Camera.Get(stage, camera_path), camera_path

    constrained = stage.GetPrimAtPath(paths["constrained"])
    visibility = UsdGeom.PrimvarsAPI(constrained).GetPrimvar(cycles_render.VISIBILITY_PRIMVAR.format("camera"))
    assert visibility and visibility.Get() is False, constrained

    crowd_path = cycles_render._usd_path_of(cmds, instancer)
    crowd = UsdGeom.PointInstancer.Get(stage, crowd_path)
    assert crowd and len(crowd.GetProtoIndicesAttr().Get()) == len(INSTANCE_CENTERS), crowd_path
    root, = crowd.GetPrototypesRel().GetTargets()
    assert str(root) == "/Crowd/Prototypes/SrcLamp_0" and UsdGeom.Xform.Get(stage, root), root
    prototypes = {"base": root.AppendChild("SrcLampShape"), "shade": root.AppendChild("SrcLampShade")}
    for part, group in (("base", "BaseSG"), ("shade", "ShadeSG")):
        mesh = UsdGeom.Mesh.Get(stage, prototypes[part])
        assert mesh, prototypes[part]
        binding = UsdShade.MaterialBindingAPI(mesh.GetPrim()).GetDirectBinding().GetMaterialPath()
        assert binding.name == group, (prototypes[part], binding)
    warnings = [line for line in report["warnings"].get("meshes", []) if "default surface" in line]
    assert not warnings, warnings

    light_paths = {entry["shape"]: entry["prim"] for entry in report["lights"]}
    red = UsdLux.LightAPI(stage.GetPrimAtPath(light_paths[lights["red"][0]]))
    green = UsdLux.LightAPI(stage.GetPrimAtPath(light_paths[lights["green"][0]]))
    red_links = red.GetLightLinkCollectionAPI()
    assert red_links.GetIncludeRootAttr().HasAuthoredValueOpinion(), red
    red_query = red_links.ComputeMembershipQuery()
    green_query = green.GetLightLinkCollectionAPI().ComputeMembershipQuery()
    for name in ("ground", "constrained", "parent", "with_light"):
        assert red_query.IsPathIncluded(paths[name]), paths[name]
    assert not red_query.IsPathIncluded(paths["child"]), paths["child"]
    assert red.GetShadowLinkCollectionAPI().ComputeMembershipQuery().IsPathIncluded(paths["constrained"])
    assert not green_query.IsPathIncluded(prototypes["base"]), prototypes
    assert green_query.IsPathIncluded(prototypes["shade"]), prototypes
    assert not green_query.IsPathIncluded(root), root
    print("PASS Maya mesh and camera paths, visibility, links and prototype bindings")


def measure(oiiotool, exr, lights):
    rgb = read(oiiotool, exr, "R,G,B")
    assert rgb.shape == (HEIGHT, WIDTH, 3), (exr, rgb.shape)
    centers = dict(CUBE_CENTERS)
    for side, (x, y, z) in INSTANCE_CENTERS.items():
        centers[f"{side}_base"] = (x, y, z)
        centers[f"{side}_shade"] = (x + SHADE_OFFSET, y, z)

    def average(x, z, channel):
        pixels_per_unit = WIDTH / CAMERA_WIDTH
        col = round(WIDTH / 2 + x * pixels_per_unit)
        row = round(HEIGHT / 2 + z * pixels_per_unit)
        return float(rgb[row - 4:row + 5, col - 4:col + 5, channel].mean())

    result = {}
    for name, (_, channel, direction) in lights.items():
        lit = average(0, -5, channel)
        assert np.isfinite(lit) and lit > 1e-4, (exr, name, lit)
        regions = {}
        for region, (x, y, z) in centers.items():
            shadow_x, _, shadow_z = np.array((x, y, z)) - (y / direction[1]) * direction
            regions[region] = {"object_to_ground": average(x, z, channel) / lit,
                               "shadow_darkness": 1 - average(shadow_x, shadow_z, channel) / lit}
        result[name] = regions
    return result


def check_metrics(actual, reference):
    deltas = []
    for light, regions in actual.items():
        for region, metrics in regions.items():
            for metric, value in metrics.items():
                expected = reference[light][region][metric]
                delta = value - expected
                print(f"  {light} {region} {metric} Arnold {expected:.5f}, Cycles {value:.5f}, delta {delta:+.5f}")
                deltas.append(delta)
    np.testing.assert_allclose(deltas, 0, rtol=0, atol=ARNOLD_ATOL)

    # The scene's own ratios (albedo over ground), which kick matched exactly on 26 Nov 2026.
    for renderer in (reference, actual):
        for light in ("red", "green", "blue"):
            assert abs(renderer[light]["constrained"]["object_to_ground"] - 1) < 0.05, renderer
            assert abs(renderer[light]["with_light"]["object_to_ground"] - 1) < 0.05, renderer
        assert renderer["red"]["constrained"]["shadow_darkness"] > 0.9, renderer
        assert renderer["red"]["parent"]["object_to_ground"] > 0.9, renderer
        assert renderer["red"]["child"]["object_to_ground"] < 0.05, renderer
        for side in INSTANCE_CENTERS:
            assert renderer["green"][f"{side}_base"]["object_to_ground"] < 0.05, renderer
            for channel, light in enumerate(("red", "green", "blue")):
                shade = renderer[light][f"{side}_shade"]["object_to_ground"]
                assert abs(shade - SHADE_COLOR[channel] / GROUND_COLOR[channel]) < 0.05, renderer
                if light != "green":
                    base = renderer[light][f"{side}_base"]["object_to_ground"]
                    assert abs(base - BASE_COLOR[channel] / GROUND_COLOR[channel]) < 0.05, renderer


def verify(cmds, root, args):
    import cycles_render
    import silica_maya

    oiiotool = args.oiiotool or silica_maya._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    install = cycles_render.require_install()
    refresh = arnold_reference.refresh_requested()
    references = {} if refresh else arnold_reference.load(REFERENCE, required_cases=(CASE,))
    camera_shape, shapes, lights, instancer = build_scene(cmds)
    stage = root / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=camera_shape, width=WIDTH, height=HEIGHT, spp=SPP)
    check_stage(cmds, stage, report, camera_shape, shapes, lights, instancer)
    if refresh:
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, camera_shape, root, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
            light_links=1, shadow_links=2)
        references[CASE] = measure(oiiotool, arnold_exr, lights)

    exr = root / f"cycles-{args.device.lower()}.exr"
    command = [str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device", args.device,
               "--width", str(WIDTH), "--height", str(HEIGHT), "--samples", str(SPP),
               "--max-bounces", "0", "--diffuse-bounces", "0", "--glossy-bounces", "0",
               "--transmission-bounces", "0", "--adaptive-threshold", "0",
               "--output", f"beauty={exr}"]
    with exr.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    check_metrics(measure(oiiotool, exr, lights), references[CASE])
    if refresh:
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, references, {**meta, "width": WIDTH, "height": HEIGHT, "aa": ARNOLD_AA})
    print(f"PASS constrained-camera and compound-mesh RGB lighting and shadows vs Arnold ({args.device})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-merge-paths-") as scratch:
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
