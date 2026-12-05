"""Render equivalent Maya and Cycles fixtures and report time to a fixed error threshold."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 480, 270
THRESHOLD = 0.03
SCENES = {
    "studio": {
        "camera": (0, 2.55, 8.5), "pitch": -12, "lens": 42,
        "boxes": [("floor", (0, -0.15, 0), (16, 0.3, 16)), ("back", (0, 2.7, -5), (16, 6, 0.2))],
    },
    "window": {
        "camera": (0, 2.0, 4.35), "pitch": -9, "lens": 33,
        "boxes": [
            ("floor", (0, -0.15, 0), (8, 0.3, 10)), ("back", (0, 2.3, -5), (8, 5, 0.2)),
            ("front", (0, 2.3, 5), (8, 5, 0.2)), ("left", (-4, 2.3, 0), (0.2, 5, 10)),
            ("right", (4, 2.3, 0), (0.2, 5, 10)), ("ceiling_left", (-2.5, 4.8, 0), (3, 0.2, 10)),
            ("ceiling_right", (2.5, 4.8, 0), (3, 0.2, 10)),
            ("ceiling_near", (0, 4.8, 2.55), (2, 0.2, 4.9)),
            ("ceiling_far", (0, 4.8, -3.4), (2, 0.2, 3.2)),
        ],
    },
}
MATERIALS = {
    "floor": ((0.19, 0.19, 0.19), 0.8, 0.0, 0.0),
    "wall": ((0.52, 0.52, 0.52), 0.82, 0.0, 0.0),
    "matte": ((0.62, 0.16, 0.07), 0.52, 0.0, 0.0),
    "metal": ((0.6, 0.7, 0.8), 0.28, 1.0, 0.0),
    "glass": ((1.0, 1.0, 1.0), 0.07, 0.0, 1.0),
}


def maya_export(root, arnold):
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    maya.standalone.initialize()
    try:
        from maya import cmds
        from maya.api import OpenMaya as om
        import silica_maya as silica

        for name, scene in SCENES.items():
            cmds.file(new=True, force=True)
            cmds.colorManagementPrefs(edit=True, renderingSpaceName="scene-linear Rec.709-sRGB")
            cmds.setAttr("defaultResolution.width", WIDTH)
            cmds.setAttr("defaultResolution.height", HEIGHT)
            cmds.setAttr("defaultResolution.deviceAspectRatio", WIDTH / HEIGHT)
            cmds.setAttr("defaultResolution.pixelAspect", 1)
            cam, shape = cmds.camera(name="QualityCamera")
            cmds.setAttr(f"{cam}.translate", *scene["camera"], type="double3")
            cmds.setAttr(f"{cam}.rotateX", scene["pitch"])
            cmds.setAttr(f"{shape}.focalLength", scene["lens"])
            cmds.setAttr(f"{shape}.horizontalFilmAperture", 36 / 25.4)
            cmds.setAttr(f"{shape}.verticalFilmAperture", 36 / 25.4 * HEIGHT / WIDTH)
            cmds.setAttr(f"{shape}.filmFit", 1)
            groups = {}
            for material, (color, roughness, metal, transmission) in MATERIALS.items():
                shader = cmds.shadingNode("standardSurface", asShader=True, name=material)
                group = groups[material] = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
                cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
                cmds.setAttr(f"{shader}.base", 1)
                cmds.setAttr(f"{shader}.baseColor", *color, type="double3")
                cmds.setAttr(f"{shader}.specular", 1)
                cmds.setAttr(f"{shader}.specularRoughness", roughness)
                cmds.setAttr(f"{shader}.specularIOR", 1.5)
                cmds.setAttr(f"{shader}.metalness", metal)
                cmds.setAttr(f"{shader}.transmission", transmission)

            meshes = []
            for label, center, size in scene["boxes"]:
                mesh = cmds.polyCube(name=label, width=size[0], height=size[1], depth=size[2])[0]
                cmds.move(*center, mesh)
                meshes.append((mesh, "floor" if label == "floor" else "wall", False))
            for material, x in (("matte", -1.45), ("metal", 0), ("glass", 1.45)):
                mesh = cmds.polySphere(name=f"{material}_sphere", radius=0.63, sx=48, sy=32)[0]
                cmds.move(x, 0.63, 0, mesh)
                meshes.append((mesh, material, True))

            geometry = []
            for mesh, material, smooth in meshes:
                cmds.sets(mesh, edit=True, forceElement=groups[material])
                mesh_path = om.MSelectionList().add(mesh).getDagPath(0)
                mesh_path.extendToShape()
                fn = om.MFnMesh(mesh_path)
                counts, indices = fn.getVertices()
                faces, first = [], 0
                for count in counts:
                    faces.append(list(indices[first:first + count]))
                    first += count
                points = [(p.x, -p.z, p.y) for p in fn.getPoints(om.MSpace.kWorld)]
                geometry.append({"name": mesh, "material": material, "smooth": smooth, "points": points, "faces": faces})

            out = root / name
            out.mkdir()
            (out / "mesh.json").write_text(json.dumps(geometry))
            if arnold:
                cmds.loadPlugin("mtoa", quiet=True)
                import mtoa.core

                mtoa.core.createOptions()
                sky_shape = cmds.createNode("aiSkyDomeLight", name="QualitySky")
                cmds.setAttr(f"{sky_shape}.portalMode", 0)
                for plug, value in (("GI_diffuse_depth", 3), ("GI_specular_depth", 4),
                                    ("GI_transmission_depth", 6), ("GI_total_depth", 8),
                                    ("GI_diffuse_samples", 1), ("GI_specular_samples", 1),
                                    ("GI_transmission_samples", 1), ("enable_adaptive_sampling", False)):
                    cmds.setAttr(f"defaultArnoldRenderOptions.{plug}", value)
                # Some Maya installations retain a reference to a default imager in the ASS driver.
                path = out / "scene.ass"
                before = time.perf_counter()
                cmds.arnoldExportAss(f=str(path), cam=shape, mask=255)
                (out / "arnold-export.json").write_text(json.dumps(time.perf_counter() - before))
                source = re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", path.read_text())
                # The generated fixtures use Maya's default linking. Empty explicit groups exported by
                # MtoA would exclude the skydome and prevent the room geometry from casting shadows.
                source = source.replace("\n use_light_group on\n", "\n use_light_group off\n")
                path.write_text(source.replace("\n use_shadow_group on\n", "\n use_shadow_group off\n"))
    finally:
        maya.standalone.uninitialize()


def cycles_render(out, name, spp, denoise=False):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup = SCENES[name]
    for data in json.loads((out / "mesh.json").read_text()):
        mesh = bpy.data.meshes.new(data["name"])
        mesh.from_pydata(data["points"], [], data["faces"])
        mesh.update()
        for polygon in mesh.polygons:
            polygon.use_smooth = data["smooth"]
        obj = bpy.data.objects.new(data["name"], mesh)
        scene.collection.objects.link(obj)
        color, roughness, metal, transmission = MATERIALS[data["material"]]
        material = bpy.data.materials.new(data["material"])
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        for key, value in (("Base Color", (*color, 1)), ("Roughness", roughness), ("Metallic", metal),
                           ("Transmission Weight", transmission), ("IOR", 1.5)):
            shader.inputs[key].default_value = value
        mesh.materials.append(material)

    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    x, y, z = setup["camera"]
    camera.location = (x, -z, y)
    camera.rotation_euler.x = math.radians(90 + setup["pitch"])
    camera.data.lens = setup["lens"]
    camera.data.sensor_width = 36
    camera.data.sensor_fit = "HORIZONTAL"
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (1, 1, 1, 1)
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type == "METAL"
    devices = [device.name for device in prefs.devices if device.use]
    if not devices:
        raise RuntimeError("Cycles Metal GPU was not enabled.")
    print("QUALITY_CYCLES_DEVICE " + ", ".join(devices), flush=True)
    scene.cycles.device = "GPU"
    scene.cycles.samples = spp
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = denoise
    if denoise:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_use_gpu = True
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.sample_clamp_indirect = 0
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(out / ("cycles-oidn" if denoise else "cycles") / f"{spp}.exr")
    bpy.ops.render.render(write_still=True)


def read_rgb(oiio, exr):
    import numpy as np
    from silica_pipeline import read_exr_pixels

    image = read_exr_pixels(exr, oiio)
    assert image.shape == (HEIGHT, WIDTH, 3), exr
    assert np.isfinite(image).all() and image.max() > 0.01, exr
    return image


def relative_error(image, reference):
    import numpy as np

    return float(np.linalg.norm(image - reference) / np.linalg.norm(reference))


def benchmark(args):
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    import silica_pipeline as silica

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    oiio = silica.find_tool("oiiotool")
    if not oiio:
        raise RuntimeError("OpenImageIO is required to read linear benchmark EXRs.")
    env = dict(os.environ, BLENDER_USER_CONFIG=str(output / "blender-prefs"))
    report_path = output / "report.json"
    if args.continue_run:
        report = json.loads(report_path.read_text())
        if report.get("schema") != 2:
            raise ValueError("Start the Cycles/Arnold benchmark in a new output directory.")
        if report["references_spp"] != args.reference or report["resolution"] != [WIDTH, HEIGHT]:
            raise ValueError("Continue with the same fixture, resolution and reference sample count.")
    else:
        if report_path.exists():
            raise FileExistsError("Choose a new output directory or use --continue-run.")
        maya_env = dict(os.environ, MAYA_APP_DIR=str(output / "maya-prefs"))
        with (output / "maya.log").open("w") as log:
            subprocess.run([args.mayapy, __file__, "--maya-export", str(output), *(["arnold"] if args.kick else [])],
                           env=maya_env, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = {"schema": 2, "resolution": [WIDTH, HEIGHT], "relative_rmse_target": THRESHOLD,
                  "references_spp": args.reference, "timing": "median process wall time including EXR write",
                  "peak_rss": "maximum resident process bytes; GPU memory not separately attributed", "scenes": {}}
    for name in SCENES:
        root = output / name
        engines = ["cycles"] + (["arnold"] if args.kick else [])
        variants = engines + ["cycles-oidn"]
        scene_report = report["scenes"].setdefault(name, {"modes": {}, "reference_differences": {}})
        scene_report["export_seconds"] = {path.stem.split("-")[0]: json.loads(path.read_text())
                                          for path in root.glob("*-export.json")}
        references = {}
        for label in variants:
            engine = label.removesuffix("-oidn")
            denoise = label.endswith("-oidn")
            folder = root / label
            folder.mkdir(exist_ok=True)
            levels = args.samples if denoise else (args.reference, *args.samples)
            mode = scene_report["modes"].setdefault(label, {
                "device": {"cycles": "Metal", "arnold": "CPU"}[engine], "runs": [],
            })
            mode.pop("unavailable", None)
            results = mode["runs"]
            for spp in levels:
                exr = folder / f"{spp}.exr"
                if any(run["spp"] == spp for run in results):
                    if spp == args.reference:
                        references[engine] = read_rgb(oiio, exr)
                    continue
                sqrt = math.isqrt(spp)
                if engine == "cycles":
                    command = [args.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                               "--python", __file__, "--", "--silica-cycles-worker", str(root), name, str(spp), str(int(denoise))]
                else:
                    command = [args.kick, "-dw", "-i", str(root / "scene.ass"), "-o", str(exr), "-as", str(sqrt), "-v", "4"]
                times, peaks = [], []
                for iteration in range(1 if spp == args.reference else args.repeats):
                    log = folder / f"{spp}-{iteration}.log"
                    for attempt in range(2 if engine == "arnold" else 1):
                        start = time.perf_counter()
                        with log.open("w") as stream:
                            run = subprocess.run(["/usr/bin/time", "-l", *command], env=env, stdout=stream,
                                                 stderr=subprocess.STDOUT, timeout=600)
                        wall = time.perf_counter() - start
                        text = log.read_text()
                        if not run.returncode:
                            break
                        if engine != "arnold" or "failed authorization" not in text:
                            raise RuntimeError(f"{label} returned {run.returncode}. See {log}.")
                        if attempt == 1:
                            mode["unavailable"] = "Arnold batch authorization failed twice."
                    if mode.get("unavailable"):
                        break
                    peak, = re.findall(r"(?m)^\s*(\d+)\s+maximum resident set size", text)
                    assert exr.stat().st_size > 0, log
                    if engine == "cycles":
                        assert "QUALITY_CYCLES_DEVICE " in text, log
                    elif re.search(r"watermark|license.*(?:fail|unavailable)", text, flags=re.I):
                        raise RuntimeError(f"Arnold output did not pass the license check: {log}")
                    times.append(round(wall, 4))
                    peaks.append(int(peak))
                if mode.get("unavailable"):
                    print(name, mode["unavailable"], flush=True)
                    silica.write_json(report_path, report)
                    break
                if engine == "arnold":
                    header = subprocess.check_output([oiio, "--info", "-v", str(exr)], text=True)
                    assert 'arnold/license_state: "valid"' in header, exr
                image = read_rgb(oiio, exr)
                if spp == args.reference:
                    references[engine] = image
                error = relative_error(image, references[engine])
                results.append({"spp": spp, "wall_seconds": times, "median_seconds": round(statistics.median(times), 4),
                                "peak_rss_bytes": max(peaks), "relative_rmse": round(error, 6), "reference": spp == args.reference})
                print(name, label, results[-1], flush=True)
                silica.write_json(report_path, report)
            shots = [run for run in results if not run["reference"] and run["relative_rmse"] <= THRESHOLD]
            mode["best_at_target"] = min(shots, key=lambda run: run["median_seconds"]) if shots else None
        for engine in engines[1:]:
            if engine in references and "cycles" in references:
                scene_report["reference_differences"][f"{engine}_vs_cycles"] = round(
                    relative_error(references[engine], references["cycles"]), 6,
                )
        silica.write_json(report_path, report)


if __name__ == "__main__":
    if "--maya-export" in sys.argv:
        position = sys.argv.index("--maya-export")
        maya_export(Path(sys.argv[position + 1]), "arnold" in sys.argv[position + 2:])
    elif "--silica-cycles-worker" in sys.argv:
        path, scene, samples, clean = sys.argv[sys.argv.index("--silica-cycles-worker") + 1:]
        cycles_render(Path(path), scene, int(samples), bool(int(clean)))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--mayapy", required=True)
        parser.add_argument("--blender", required=True)
        parser.add_argument("--kick")
        parser.add_argument("--continue-run", action="store_true")
        parser.add_argument("--samples", type=int, nargs="+", default=(4, 16, 64, 144))
        parser.add_argument("--reference", type=int, default=400)
        parser.add_argument("--repeats", type=int, default=3)
        args = parser.parse_args()
        if args.repeats < 1 or not all(0 < value < args.reference and math.isqrt(value) ** 2 == value
                                       for value in args.samples) or math.isqrt(args.reference) ** 2 != args.reference:
            parser.error("Use positive perfect-square sample counts below a perfect-square reference.")
        benchmark(args)
