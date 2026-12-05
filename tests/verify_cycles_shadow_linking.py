"""Measure final-frame shadow linking and Maya particle instancer links on CPU or Metal.

Refresh Arnold measurements with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_shadow_linking.py.
With no refresh the script reads arnold_reference.json. Use --keep to retain USD, ASS, EXR and kick logs.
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

REFERENCE = Path(__file__).stem
WIDTH, HEIGHT, CAMERA_WIDTH, SPP, ARNOLD_AA = 256, 176, 9.6, 64, 5
CUBES = {"A": -2.2, "B": 2.2}
SPHERES = {"I0": -3.0, "I1": -1.0, "I2": 2.4}
CASES = ("shadow-only", "follows-light", "instancer-baseline", "instancer-source-break", "instancer-particle-break")
# Measured 26 Nov 2026 (CPU, kick 7.5.4.0): every cube metric within 1e-5 of Arnold.
CUBE_ATOL = {"shadow_darkness": 0.03, "object_to_ground": 0.03}
# Measured 26 Nov 2026: instances follow their source shape's links in kick (the particle shape's links do
# nothing); Cycles within 0.016 of Arnold (Arnold keeps a 0.015 shadow residue when the source is unlinked).
INSTANCER_ATOL = {"shadow_darkness": 0.03, "object_to_ground": 0.03}
# Linked objects measured 1.0-1.02 of the ground, unlinked 0; kept shadows 1.0, removed ones 0-0.015.
LINKED_OBJECT_MIN = 0.9
UNLINKED_OBJECT_MAX = 0.05
BLOCKED_SHADOW_MIN = 0.9
UNBLOCKED_SHADOW_MAX = 0.05


def build_scene(cmds, case):
    import mtoa.core

    cmds.file(new=True, force=True)
    mtoa.core.createOptions()
    options = "defaultArnoldRenderOptions"
    cmds.setAttr(f"{options}.lightLinking", 1)
    cmds.setAttr(f"{options}.shadowLinking", 1 if case == "follows-light" else 2)
    cmds.setAttr("lambert1.color", 0.7, 0.7, 0.7, type="double3")
    cmds.setAttr("lambert1.diffuse", 1)

    camera, camera_shape = cmds.camera(name="ShadowCamera", orthographic=True, orthographicWidth=CAMERA_WIDTH)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)  # horizontal
    cmds.setAttr(f"{camera}.translateY", 10)
    cmds.setAttr(f"{camera}.rotateX", -90)
    ground = cmds.polyPlane(name="Ground", width=12, height=9, subdivisionsX=1, subdivisionsY=1)[0]
    key = cmds.directionalLight(name="Key", intensity=1)
    key_transform, = cmds.listRelatives(key, parent=True, fullPath=True)
    cmds.setAttr(f"{key_transform}.rotateX", -45)
    cmds.setAttr(f"{key}.aiCastShadows", True)
    cmds.setAttr(f"{key}.aiAngle", 0)
    key = cmds.ls(key, long=True)[0]

    ground_shape = cmds.listRelatives(ground, shapes=True, fullPath=True)[0]
    if case in ("shadow-only", "follows-light"):
        for name, x in CUBES.items():
            cube = cmds.polyCube(name=name, width=0.95, height=0.95, depth=0.95)[0]
            cmds.move(x, 1.6, 0, cube)
        cmds.lightlink(b=True, light=key, object="A", shadow=case == "shadow-only")
        target = cmds.listRelatives("A", shapes=True, fullPath=True)[0]
    else:
        source = cmds.polySphere(name="Source", radius=0.63)[0]
        # Keep the source at the origin, outside all measured regions.
        _, particle_shape = cmds.particle(name="Positions", position=[(x, 1.8, 0) for x in SPHERES.values()])
        cmds.particleInstancer(particle_shape, name="Crowd", addObject=True, object=source,
                               position="worldPosition")
        target, = cmds.ls(type="instancer", long=True)
        if case != "instancer-baseline":
            edited = source if case == "instancer-source-break" else particle_shape
            for shadow in (False, True):
                cmds.lightlink(b=True, light=key, object=edited, shadow=shadow)
    for shader in cmds.ls(type="openPBRSurface") or []:
        cmds.setAttr(f"{shader}.specularWeight", 0)
    return camera, camera_shape, key, ground_shape, target


def check_stage(cmds, stage_path, report, case, key, ground, target):
    import cycles_render
    from pxr import Sdf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(stage_path))
    light_path = next(entry["prim"] for entry in report["lights"] if entry["shape"] == key)
    light = UsdLux.LightAPI(stage.GetPrimAtPath(light_path))
    ground_path = Sdf.Path(cycles_render._usd_path_of(cmds, ground))
    target_path = Sdf.Path(cycles_render._usd_path_of(cmds, target))
    if case.startswith("instancer-"):
        instancer = UsdGeom.PointInstancer.Get(stage, target_path)
        assert instancer and len(instancer.GetProtoIndicesAttr().Get()) == len(SPHERES), target_path
        prototype_path, = instancer.GetPrototypesRel().GetTargets()
        assert prototype_path == Sdf.Path("/Crowd/Prototypes/Source_0"), prototype_path
        target_path = prototype_path

    light_linked = case not in ("follows-light", "instancer-source-break")
    shadow_linked = case not in ("shadow-only", "follows-light", "instancer-source-break")
    for collection, linked in ((light.GetLightLinkCollectionAPI(), light_linked),
                               (light.GetShadowLinkCollectionAPI(), shadow_linked)):
        if case == "instancer-baseline":
            assert not collection.GetIncludeRootAttr().HasAuthoredValueOpinion(), collection
        query = collection.ComputeMembershipQuery()
        assert query.IsPathIncluded(ground_path), (case, collection, ground_path)
        assert query.IsPathIncluded(target_path) == linked, (case, collection, target_path)


def measure(oiiotool, exr, case):
    rgb = read(oiiotool, exr, "R,G,B")
    assert rgb.shape == (HEIGHT, WIDTH, 3), (exr, rgb.shape)

    def average(x, z):
        pixels_per_unit = WIDTH / CAMERA_WIDTH
        col = round(WIDTH / 2 + x * pixels_per_unit)
        row = round(HEIGHT / 2 + z * pixels_per_unit)
        return float(rgb[row - 2:row + 3, col - 2:col + 3].mean())

    lit = average(4.0, -1.6)
    assert np.isfinite(lit) and lit > 0, (exr, lit)
    centers, shadow_z = (SPHERES, -1.8) if case.startswith("instancer-") else (CUBES, -1.6)
    regions = {name: {"shadow_darkness": 1 - average(x, shadow_z) / lit,
                      "object_to_ground": average(x, 0) / lit} for name, x in centers.items()}
    assert all(np.isfinite(value) for metrics in regions.values() for value in metrics.values()), regions
    return regions


def check_metrics(case, actual, reference):
    tolerance = INSTANCER_ATOL if case.startswith("instancer-") else CUBE_ATOL
    for name, metrics in actual.items():
        for metric, value in metrics.items():
            expected = reference[name][metric]
            print(f"  {name} {metric} Arnold {expected:.5f}, Cycles {value:.5f}, delta {value - expected:+.5f}")
            if tolerance[metric] is not None:
                np.testing.assert_allclose(value, expected, atol=tolerance[metric], rtol=0,
                                           err_msg=f"{case} {name} {metric}")

        shadow_broken = (case == "instancer-source-break" or
                         case in ("shadow-only", "follows-light") and name == "A")
        light_broken = case == "instancer-source-break" or case == "follows-light" and name == "A"
        bound = UNBLOCKED_SHADOW_MAX if shadow_broken else BLOCKED_SHADOW_MIN
        if bound is not None:
            darkness = metrics["shadow_darkness"]
            assert (darkness <= bound if shadow_broken else darkness >= bound), (case, name, metrics)
        bound = UNLINKED_OBJECT_MAX if light_broken else LINKED_OBJECT_MIN
        if bound is not None:
            brightness = metrics["object_to_ground"]
            assert (brightness <= bound if light_broken else brightness >= bound), (case, name, metrics)


def verify(cmds, root, args):
    import cycles_render
    import silica_maya

    oiiotool = args.oiiotool or silica_maya._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    install = cycles_render.require_install()
    refresh = arnold_reference.refresh_requested()
    reference = {} if refresh else arnold_reference.load(REFERENCE, required_cases=(*CASES, TWO_SOURCES, COMPOUND))
    for case in CASES:
        case_dir = root / case
        case_dir.mkdir(exist_ok=True)
        camera, camera_shape, key, ground, target = build_scene(cmds, case)
        stage = case_dir / "cycles.usda"
        report = cycles_render.export_stage(cmds, stage, camera=camera, width=WIDTH, height=HEIGHT, spp=SPP)
        check_stage(cmds, stage, report, case, key, ground, target)

        if refresh:
            arnold_exr = arnold_reference.export_and_render_ass(
                cmds, camera_shape, case_dir, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
                diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
                # arnoldExportAss takes MtoA's modes, not booleans: shadowLinks=True (1) meant
                # Follows Light Linking and dropped the scene's Maya shadow links.
                light_links=1, shadow_links=cmds.getAttr("defaultArnoldRenderOptions.shadowLinking"),
            )
            reference[case] = measure(oiiotool, arnold_exr, case)

        exr = case_dir / f"cycles-{args.device.lower()}.exr"
        cmd = [str(install.driver), "--input", str(stage), "--camera", report["camera"],
               "--device", args.device, "--width", str(WIDTH), "--height", str(HEIGHT),
               "--samples", str(SPP), "--max-bounces", "1", "--diffuse-bounces", "0",
               "--adaptive-threshold", "0", "--output", f"beauty={exr}"]
        with (case_dir / f"cycles-{args.device.lower()}.log").open("w") as log:
            subprocess.run(cmd, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
        actual = measure(oiiotool, exr, case)
        print(f"{case} ({args.device})")
        check_metrics(case, actual, reference[case])

    verify_two_sources(cmds, root, args, oiiotool, install, refresh, reference)
    verify_compound_source(cmds, root, args, oiiotool, install, refresh, reference)

    if refresh:
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, reference, {**meta, "width": WIDTH, "height": HEIGHT, "aa": ARNOLD_AA})
    print("PASS stage link memberships and image measurement")
    verify_mesh_light_instancer(cmds, root, args, oiiotool, install)


TWO_SOURCES = "instancer-two-sources"


def verify_two_sources(cmds, root, args, oiiotool, install, refresh, reference):
    """A particle instancer with two sources that keep different links (main session's audit, 26 Nov 2026):
    the red light's shadow link to SrcCube is broken, the green light's illumination link to SrcSphere is
    broken. Arnold: the sphere instance shadows red, the cube instance does not; green lights the cube instance,
    not the sphere. Each light's collection names one prototype explicitly; before the fix hdCycles matched
    neither (UsdImaging propagates point instancer prototypes to other scene index paths)."""
    import mtoa.core
    import cycles_render

    cmds.file(new=True, force=True)
    mtoa.core.createOptions()
    options = "defaultArnoldRenderOptions"
    cmds.setAttr(f"{options}.lightLinking", 1)
    cmds.setAttr(f"{options}.shadowLinking", 2)
    cmds.setAttr("lambert1.color", 0.7, 0.7, 0.7, type="double3")
    cmds.setAttr("lambert1.diffuse", 1)
    camera, camera_shape = cmds.camera(name="ShadowCamera", orthographic=True, orthographicWidth=CAMERA_WIDTH)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)
    cmds.setAttr(f"{camera}.translateY", 10)
    cmds.setAttr(f"{camera}.rotateX", -90)
    cmds.polyPlane(name="Ground", width=12, height=9, subdivisionsX=1, subdivisionsY=1)
    sphere = cmds.polySphere(name="SrcSphere", radius=0.63)[0]
    cube = cmds.polyCube(name="SrcCube", width=0.95, height=0.95, depth=0.95)[0]
    for node in (sphere, cube):
        cmds.move(0, -20, 0, node)  # under the ground, out of the camera's view
    centers = {"sphere": -2.5, "cube": 2.5}
    _, particles = cmds.particle(name="Spots", position=[(x, 1.8, 0) for x in centers.values()])
    cmds.addAttr(particles, longName="objectIndexPP", dataType="doubleArray")
    cmds.setAttr(f"{particles}.objectIndexPP", [0.0, 1.0], type="doubleArray")
    cmds.setAttr(f"{particles}.visibility", False)
    instancer = cmds.particleInstancer(particles, name="Crowd", addObject=True, object=[sphere, cube],
                                       position="worldPosition")
    cmds.particleInstancer(particles, edit=True, name=instancer, objectIndex="objectIndexPP")
    lights = {}
    for name, color in (("Red", (1, 0, 0)), ("Green", (0, 1, 0))):
        shape = cmds.directionalLight(name=name, intensity=1)
        cmds.setAttr(f"{cmds.listRelatives(shape, parent=True)[0]}.rotateX", -45)
        cmds.setAttr(f"{shape}.color", *color, type="double3")
        cmds.setAttr(f"{shape}.aiCastShadows", True)
        cmds.setAttr(f"{shape}.aiAngle", 0)
        lights[name] = cmds.ls(shape, long=True)[0]
    for shader in cmds.ls(type="openPBRSurface") or []:
        cmds.setAttr(f"{shader}.specularWeight", 0)
    cmds.lightlink(b=True, shadow=True, light=lights["Red"], object=cube)
    cmds.lightlink(b=True, light=lights["Green"], object=sphere)

    folder = root / TWO_SOURCES
    folder.mkdir(exist_ok=True)
    stage = folder / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=camera, width=WIDTH, height=HEIGHT, spp=SPP)

    def regions(exr):
        rgb = read(oiiotool, exr, "R,G,B")

        def average(x, z, channel):
            col = round(WIDTH / 2 + x * WIDTH / CAMERA_WIDTH)
            row = round(HEIGHT / 2 + z * WIDTH / CAMERA_WIDTH)
            return float(rgb[row - 2:row + 3, col - 2:col + 3, channel].mean())

        red_lit, green_lit = average(4.0, 1.5, 0), average(4.0, 1.5, 1)
        return {name: {"red_shadow_darkness": 1 - average(x, -1.8, 0) / red_lit,
                       "green_object_to_ground": average(x, 0, 1) / green_lit} for name, x in centers.items()}

    if refresh:
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, camera_shape, folder, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1, light_links=1, shadow_links=2)
        reference[TWO_SOURCES] = regions(arnold_exr)
    exr = folder / f"cycles-{args.device.lower()}.exr"
    cmd = [str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device", args.device,
           "--width", str(WIDTH), "--height", str(HEIGHT), "--samples", str(SPP), "--max-bounces", "1",
           "--diffuse-bounces", "0", "--adaptive-threshold", "0", "--output", f"beauty={exr}"]
    subprocess.run(cmd, env=install.env(), check=True, capture_output=True)
    actual = regions(exr)
    print(f"{TWO_SOURCES} ({args.device})")
    expected = {"sphere": {"red_shadow_darkness": 1.0, "green_object_to_ground": 0.0},
                "cube": {"red_shadow_darkness": 0.0, "green_object_to_ground": 1.0}}
    for name, metrics in actual.items():
        for metric, value in metrics.items():
            arnold = reference[TWO_SOURCES][name][metric]
            print(f"  {name} {metric} Arnold {arnold:.5f}, Cycles {value:.5f}, delta {value - arnold:+.5f}")
            tolerance = INSTANCER_ATOL[metric.split("_", 1)[1]]  # red_shadow_darkness -> shadow_darkness
            np.testing.assert_allclose(value, arnold, atol=tolerance, rtol=0, err_msg=f"{TWO_SOURCES} {name} {metric}")
            assert abs(arnold - expected[name][metric]) < 0.1, (name, metric, arnold)
    print(f"PASS two instancer sources keep their own light and shadow links ({args.device})")


COMPOUND = "instancer-compound-namespaced"


def verify_compound_source(cmds, root, args, oiiotool, install, refresh, reference):
    """One instancer input with two mesh shapes under one namespaced transform (a referenced crowd asset):
    asset:Lamp with asset:BaseShape (left) and asset:ShadeShape (right), each with its own shading group. The
    red key's illumination link to BaseShape and its shadow link to ShadeShape are broken. Each shape's copy
    must keep its own links and material: base copies unlit by the key but shadowing, shade copies lit but not
    shadowing (main session's audit, findings 2 and 3, 26 Nov 2026)."""
    import mtoa.core
    import cycles_render

    cmds.file(new=True, force=True)
    mtoa.core.createOptions()
    options = "defaultArnoldRenderOptions"
    cmds.setAttr(f"{options}.lightLinking", 1)
    cmds.setAttr(f"{options}.shadowLinking", 2)
    camera, camera_shape = cmds.camera(name="ShadowCamera", orthographic=True, orthographicWidth=CAMERA_WIDTH)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)
    cmds.setAttr(f"{camera}.translateY", 10)
    cmds.setAttr(f"{camera}.rotateX", -90)
    ground = cmds.polyPlane(name="Ground", width=12, height=9, subdivisionsX=1, subdivisionsY=1)[0]
    cmds.namespace(add="asset")
    parts = {}
    for name, x in (("Base", -0.6), ("Shade", 0.6)):
        sphere = cmds.polySphere(name=f"asset:{name}", radius=0.45, constructionHistory=False)[0]
        cmds.move(x, 0, 0, sphere)
        cmds.makeIdentity(sphere, apply=True, translate=True)
        material = cmds.shadingNode("lambert", asShader=True, name=f"asset:{name}Mtl")
        cmds.setAttr(f"{material}.color", 0.7, 0.7, 0.7, type="double3")
        group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"asset:{name}SG")
        cmds.connectAttr(f"{material}.outColor", f"{group}.surfaceShader")
        cmds.sets(sphere, edit=True, forceElement=group)
        parts[name] = sphere
    lamp = cmds.rename(parts["Base"], "asset:Lamp")
    base_shape = cmds.rename(cmds.listRelatives(lamp, shapes=True, fullPath=True)[0], "asset:BaseShape")
    shade_shape = cmds.listRelatives(parts["Shade"], shapes=True, fullPath=True)[0]
    shade_shape = cmds.parent(shade_shape, lamp, shape=True, relative=True)[0]
    shade_shape = cmds.rename(shade_shape, "asset:ShadeShape")
    cmds.delete(parts["Shade"])
    cmds.move(0, -20, 0, lamp)  # under the ground, out of the camera's view
    shapes = {name: cmds.ls(shape, long=True)[0] for name, shape in (("base", base_shape), ("shade", shade_shape))}
    centers = {"left": -2.5, "right": 2.5}
    _, particles = cmds.particle(name="Spots", position=[(x, 1.8, 0) for x in centers.values()])
    cmds.setAttr(f"{particles}.visibility", False)
    cmds.particleInstancer(particles, name="Crowd", addObject=True, object=[lamp], position="worldPosition")
    key = cmds.directionalLight(name="Key", intensity=1)
    cmds.setAttr(f"{cmds.listRelatives(key, parent=True)[0]}.rotateX", -45)
    cmds.setAttr(f"{key}.color", 1, 0, 0, type="double3")
    cmds.setAttr(f"{key}.aiCastShadows", True)
    cmds.setAttr(f"{key}.aiAngle", 0)
    key = cmds.ls(key, long=True)[0]
    cmds.lightlink(b=True, light=key, object=shapes["base"])
    cmds.lightlink(b=True, shadow=True, light=key, object=shapes["shade"])

    folder = root / COMPOUND
    folder.mkdir(exist_ok=True)
    stage = folder / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=camera, width=WIDTH, height=HEIGHT, spp=SPP)
    unbound = [line for line in report["warnings"].get("meshes", []) if "default surface" in line]
    assert not unbound, unbound

    def regions(exr):
        rgb = read(oiiotool, exr, "R,G,B")

        def average(x, z):
            col = round(WIDTH / 2 + x * WIDTH / CAMERA_WIDTH)
            row = round(HEIGHT / 2 + z * WIDTH / CAMERA_WIDTH)
            return float(rgb[row - 1:row + 2, col - 1:col + 2, 0].mean())

        lit = average(4.0, 1.5)
        return {f"{side}-{part}": {"shadow_darkness": 1 - average(x + dx, -1.8) / lit,
                                   "object_to_ground": average(x + dx, 0) / lit}
                for side, x in centers.items() for part, dx in (("base", -0.6), ("shade", 0.6))}

    if refresh:
        arnold_exr = arnold_reference.export_and_render_ass(
            cmds, camera_shape, folder, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA, kick=args.kick,
            diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1, light_links=1, shadow_links=2)
        reference[COMPOUND] = regions(arnold_exr)
    exr = folder / f"cycles-{args.device.lower()}.exr"
    cmd = [str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device", args.device,
           "--width", str(WIDTH), "--height", str(HEIGHT), "--samples", str(SPP), "--max-bounces", "1",
           "--diffuse-bounces", "0", "--adaptive-threshold", "0", "--output", f"beauty={exr}"]
    subprocess.run(cmd, env=install.env(), check=True, capture_output=True)
    actual = regions(exr)
    print(f"{COMPOUND} ({args.device})")
    for name, metrics in actual.items():
        for metric, value in metrics.items():
            arnold = reference[COMPOUND][name][metric]
            print(f"  {name} {metric} Arnold {arnold:.5f}, Cycles {value:.5f}, delta {value - arnold:+.5f}")
            np.testing.assert_allclose(value, arnold, atol=INSTANCER_ATOL[metric], rtol=0,
                                       err_msg=f"{COMPOUND} {name} {metric}")
    for side in centers:
        assert actual[f"{side}-base"]["object_to_ground"] < UNLINKED_OBJECT_MAX, actual
        assert actual[f"{side}-shade"]["object_to_ground"] > LINKED_OBJECT_MIN, actual
        assert actual[f"{side}-base"]["shadow_darkness"] > BLOCKED_SHADOW_MIN, actual
        assert actual[f"{side}-shade"]["shadow_darkness"] < UNBLOCKED_SHADOW_MAX, actual
    print(f"PASS compound namespaced instancer source keeps per-shape links and materials ({args.device})")


def verify_mesh_light_instancer(cmds, root, args, oiiotool, install):
    """An aiMeshLight unlinked from one of two particle-instancer sources. Its collection names the USD
    prototypes; hdCycles matches it against each instance's prototype origin (UsdImaging propagates point
    instancer prototypes to other scene index paths). 26 Nov 2026: before that, both instances went dark."""
    import mtoa.core
    import mtoa.utils
    import cycles_render

    cmds.file(new=True, force=True)
    mtoa.core.createOptions()
    cmds.setAttr("defaultArnoldRenderOptions.lightLinking", 1)
    cmds.setAttr("lambert1.color", 0.7, 0.7, 0.7, type="double3")
    width, height, camera_width = 256, 128, 8.0
    camera, camera_shape = cmds.camera(name="Top", orthographic=True, orthographicWidth=camera_width)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)
    cmds.setAttr(f"{camera}.translateY", 2)  # under the lamp, which faces down
    cmds.setAttr(f"{camera}.rotateX", -90)
    sphere = cmds.polySphere(name="S0", radius=0.6)[0]
    cube = cmds.polyCube(name="S1", width=1.0, height=1.0, depth=1.0)[0]
    for node in (sphere, cube):
        cmds.move(0, -20, 0, node)
    ground = cmds.polyPlane(name="Ground", width=10, height=6)[0]
    cmds.move(0, -0.7, 0, ground)
    _, particles = cmds.particle(name="Spots", position=[(-2.0, 0, 0), (2.0, 0, 0)])
    cmds.addAttr(particles, longName="objectIndexPP", dataType="doubleArray")
    cmds.setAttr(f"{particles}.objectIndexPP", [0.0, 1.0], type="doubleArray")
    cmds.setAttr(f"{particles}.visibility", False)
    instancer = cmds.particleInstancer(particles, name="Crowd", addObject=True, object=[sphere, cube],
                                       position="worldPosition")
    cmds.particleInstancer(particles, edit=True, name=instancer, objectIndex="objectIndexPP")
    lamp = cmds.polyPlane(name="Lamp", width=8, height=4)[0]
    cmds.move(0, 3, 0, lamp)
    cmds.rotate(180, 0, 0, lamp)
    cmds.select(lamp)
    mtoa.utils.createMeshLight()
    light = cmds.ls(type="aiMeshLight", long=True)[0]
    cmds.setAttr(f"{light}.intensity", 2)
    folder = root / "mesh-light-instancer"
    folder.mkdir(exist_ok=True)

    def render(name):
        stage = folder / f"{name}.usda"
        report = cycles_render.export_stage(cmds, stage, camera=camera, width=width, height=height, spp=16)
        exr = folder / f"{name}-{args.device.lower()}.exr"
        subprocess.run([str(install.driver), "--input", str(stage), "--camera", report["camera"], "--device",
                        args.device, "--width", str(width), "--height", str(height), "--samples", "64",
                        "--adaptive-threshold", "0", "--output", f"beauty={exr}"], env=install.env(), check=True,
                       capture_output=True)
        rgb = read(oiiotool, exr, "R,G,B")

        def average(x):
            column = round(width / 2 + x * width / camera_width)
            return float(rgb[height // 2 - 2:height // 2 + 3, column - 2:column + 3].mean())
        return {"S0": average(-2.0), "S1": average(2.0)}

    linked = render("linked")
    cmds.lightlink(b=True, light=light, object=sphere)
    unlinked = render("source-unlinked")
    assert min(linked.values()) > 0.005, linked
    assert unlinked["S0"] < 0.02 * linked["S0"], (linked, unlinked)
    assert abs(unlinked["S1"] - linked["S1"]) <= 0.1 * linked["S1"], (linked, unlinked)
    print(f"PASS mesh light unlinked from one instancer source ({args.device}): before {linked}, after {unlinked}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain stages, images and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-shadow-links-") as scratch:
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
