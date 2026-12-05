#!/usr/bin/env python3
"""Fair render-only comparison of Cycles (Metal GPU) and Arnold (CPU) on the same scenes.

1. mayapy builds each scene in Maya once and exports Arnold .ass (MtoA) and a mesh JSON that Blender turns into the same geometry.
2. Each engine renders 4, 16 and 64 spp plus a 256 spp reference at 1920x1080. Times come from
   the engines themselves, so process start-up, licence checkout and Blender start-up are out:
   Arnold "render done in" and a Cycles in-process timer
   around bpy.ops.render.render after a warm-up render.
3. Noise is the relative RMSE against the engine's own reference (clipped at its 99.9th
   percentile). Because the reference is noisy too, MSE(N) = sigma2 * (1/N + 1/R) is fitted,
   which gives the noise constant sigma2. Render time is fitted as t0 + k * N. From these:
   efficiency = 1 / (sigma2 * k), and the predicted time to reach 5 %, 2 % and 1 % error.
   The difference between engine references is reported separately: it is look/bias, not noise.

  mayapy  tests/benchmark_core_engines.py --maya-export OUT
  python3 tests/benchmark_core_engines.py OUT --mayapy ... --blender ... --kick ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_quality import MATERIALS, SCENES as BASE_SCENES  # noqa: E402

WIDTH, HEIGHT = 1920, 1080
LEVELS = (4, 16, 64)
REFERENCE = 256
TARGETS = (0.05, 0.02, 0.01)
DEPTHS = {"max": 8, "diffuse": 3, "glossy": 4, "mirror": 6}

HEAVY = {
    "camera": (0, 3.4, 12.0), "pitch": -15, "lens": 35,
    "boxes": [("floor", (0, -0.15, -2), (26, 0.3, 26)), ("back", (0, 4.0, -9), (26, 8, 0.2))],
    "grid": {"cols": 10, "rows": 6, "spacing": 1.35, "radius": 0.5, "z0": -6.0},
}
SCENES = {**BASE_SCENES, "heavy": HEAVY}


# ---------------------------------------------------------------------------
# Parsing and fitting (pure functions, unit tested)
# ---------------------------------------------------------------------------

def parse_hms(text: str) -> float:
    """'00:01:02.5' or '1:02.5' or '0:01.924' -> seconds."""
    parts = [float(p) for p in text.strip().split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60.0 + part
    return seconds


def arnold_seconds(log: str) -> float | None:
    match = re.search(r"render done in ([\d:.]+)", log)
    return parse_hms(match.group(1)) if match else None


def fit_sigma2(errors: dict[int, float], reference_spp: int) -> float:
    """Least-squares sigma2 for MSE(N) = sigma2 * (1/N + 1/R)."""
    num = den = 0.0
    for spp, err in errors.items():
        a = 1.0 / spp + 1.0 / reference_spp
        num += (err * err) * a
        den += a * a
    return num / den if den else float("nan")


def fit_time(times: dict[int, float]) -> tuple[float, float]:
    """Least-squares t(N) = t0 + k * N. Returns (t0, k)."""
    xs, ys = list(times), [times[n] for n in times]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - k * mx, k


def seconds_at_error(errors: dict[int, float], times: dict[int, float], target: float) -> float | None:
    """Time to reach `target` error, interpolated log-log between measured levels (no extrapolation)."""
    points = sorted(((errors[n], times[n]) for n in errors), reverse=True)
    for (e1, t1), (e2, t2) in zip(points, points[1:]):
        if e2 <= target <= e1 and e1 > e2:
            return t1 * (target / e1) ** (math.log(t2 / t1) / math.log(e2 / e1))
    return None


def equal_error(engines: dict) -> dict:
    """Compare engines at the largest 64-spp error among them, which every engine reaches."""
    ok = {k: v for k, v in engines.items() if "errors" in v}
    if not ok:
        return {}
    target = max(v["errors"]["64"] for v in ok.values())
    seconds = {k: seconds_at_error({int(n): e for n, e in v["errors"].items()},
                                   {int(n): t for n, t in v["seconds"].items() if n in v["errors"]}, target)
               for k, v in ok.items()}
    base = seconds.get("arnold")
    return {"target_error": target, "seconds": seconds,
            "speedup_vs_arnold": {k: base / t for k, t in seconds.items() if base and t}}


def summarize(errors: dict[int, float], times: dict[int, float], reference_spp: int) -> dict:
    sigma2 = fit_sigma2(errors, reference_spp)
    t0, k = fit_time(times)
    out = {
        "sigma2": sigma2,
        "seconds_overhead": t0,
        "seconds_per_spp": k,
        "efficiency": 1.0 / (sigma2 * k) if sigma2 > 0 and k > 0 else None,
        "sigma2_per_level": {str(n): (e * e) / (1.0 / n + 1.0 / reference_spp) for n, e in errors.items()},
    }
    for target in TARGETS:
        spp = sigma2 / (target * target)
        out[f"spp_to_{int(target * 100)}pct"] = spp
        out[f"seconds_to_{int(target * 100)}pct"] = t0 + k * spp
    return out


# ---------------------------------------------------------------------------
# Stage 1: Maya scene export (mayapy)
# ---------------------------------------------------------------------------

def _mesh_record(om, mesh, material, smooth):
    path = om.MSelectionList().add(mesh).getDagPath(0)
    path.extendToShape()
    fn = om.MFnMesh(path)
    counts, indices = fn.getVertices()
    faces, first = [], 0
    for count in counts:
        faces.append(list(indices[first:first + count]))
        first += count
    points = [(round(p.x, 6), round(-p.z, 6), round(p.y, 6)) for p in fn.getPoints(om.MSpace.kWorld)]
    return {"name": mesh, "material": material, "smooth": smooth, "points": points, "faces": faces}


def maya_export(out_root: Path) -> None:
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    maya.standalone.initialize()
    try:
        from maya import cmds
        from maya.api import OpenMaya as om
        import silica_maya as silica

        cmds.loadPlugin("mtoa", quiet=True)
        import mtoa.core

        for name, scene in SCENES.items():
            cmds.file(new=True, force=True)
            cmds.colorManagementPrefs(edit=True, renderingSpaceName="scene-linear Rec.709-sRGB")
            for attr, value in (("width", WIDTH), ("height", HEIGHT), ("deviceAspectRatio", WIDTH / HEIGHT),
                                ("pixelAspect", 1)):
                cmds.setAttr(f"defaultResolution.{attr}", value)
            cam, shape = cmds.camera(name="CoreCamera")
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
                for attr, value in (("base", 1), ("specular", 1), ("specularRoughness", roughness),
                                    ("specularIOR", 1.5), ("metalness", metal), ("transmission", transmission)):
                    cmds.setAttr(f"{shader}.{attr}", value)
                cmds.setAttr(f"{shader}.baseColor", *color, type="double3")

            meshes = []
            for label, center, size in scene["boxes"]:
                mesh = cmds.polyCube(name=label, width=size[0], height=size[1], depth=size[2])[0]
                cmds.move(*center, mesh)
                meshes.append((mesh, "floor" if label == "floor" else "wall", False))
            if "grid" in scene:
                g = scene["grid"]
                cycle = ("matte", "metal", "glass", "matte", "metal")
                for row in range(g["rows"]):
                    for col in range(g["cols"]):
                        x = (col - (g["cols"] - 1) / 2) * g["spacing"]
                        z = g["z0"] + row * g["spacing"]
                        idx = row * g["cols"] + col
                        if idx % 2:
                            mesh = cmds.polyTorus(name=f"torus{idx}", radius=g["radius"], sectionRadius=0.18,
                                                  subdivisionsAxis=128, subdivisionsHeight=64)[0]
                            cmds.rotate(70, 15 * col, 0, mesh)
                        else:
                            mesh = cmds.polySphere(name=f"sphere{idx}", radius=g["radius"], sx=128, sy=96)[0]
                        cmds.move(x, g["radius"], z, mesh)
                        meshes.append((mesh, cycle[idx % len(cycle)], True))
            else:
                for material, x in (("matte", -1.45), ("metal", 0), ("glass", 1.45)):
                    mesh = cmds.polySphere(name=f"{material}_sphere", radius=0.63, sx=48, sy=32)[0]
                    cmds.move(x, 0.63, 0, mesh)
                    meshes.append((mesh, material, True))
            for mesh, material, _ in meshes:
                cmds.sets(mesh, edit=True, forceElement=groups[material])

            out = out_root / name
            out.mkdir(parents=True, exist_ok=True)
            geometry = [_mesh_record(om, *m) for m in meshes]
            (out / "mesh.json").write_text(json.dumps(geometry))
            triangles = sum(sum(len(f) - 2 for f in m["faces"]) for m in geometry)

            mtoa.core.createOptions()
            sky_shape = cmds.createNode("aiSkyDomeLight", name="CoreSky")
            cmds.setAttr(f"{sky_shape}.portalMode", 0)
            for plug, value in (("GI_diffuse_depth", DEPTHS["diffuse"]), ("GI_specular_depth", DEPTHS["glossy"]),
                                ("GI_transmission_depth", DEPTHS["mirror"]), ("GI_total_depth", DEPTHS["max"]),
                                ("GI_diffuse_samples", 1), ("GI_specular_samples", 1),
                                ("GI_transmission_samples", 1), ("enable_adaptive_sampling", False)):
                cmds.setAttr(f"defaultArnoldRenderOptions.{plug}", value)
            ass = out / "scene.ass"
            t = time.perf_counter()
            cmds.arnoldExportAss(f=str(ass), cam=shape, mask=255)
            ass_seconds = time.perf_counter() - t
            source = re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text())
            source = source.replace("\n use_light_group on\n", "\n use_light_group off\n")
            ass.write_text(source.replace("\n use_shadow_group on\n", "\n use_shadow_group off\n"))
            (out / "export.json").write_text(json.dumps({
                "triangles": triangles, "arnold_ass_seconds": ass_seconds,
            }))
            print(f"exported {name}: {triangles} triangles, ASS {ass_seconds:.2f}s",
                  flush=True)
    finally:
        maya.standalone.uninitialize()


# ---------------------------------------------------------------------------
# Stage 2: Cycles worker (inside Blender)
# ---------------------------------------------------------------------------

def cycles_worker(root: Path, name: str, levels: list[int], out_dir: Path, timings_path: Path) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup = SCENES[name]
    materials = {}
    for key, (color, roughness, metal, transmission) in MATERIALS.items():
        material = bpy.data.materials.new(key)
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        for input_name, value in (("Base Color", (*color, 1)), ("Roughness", roughness), ("Metallic", metal),
                                  ("Transmission Weight", transmission), ("IOR", 1.5)):
            shader.inputs[input_name].default_value = value
        materials[key] = material
    for data in json.loads((root / "mesh.json").read_text()):
        mesh = bpy.data.meshes.new(data["name"])
        mesh.from_pydata(data["points"], [], data["faces"])
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", [data["smooth"]] * len(mesh.polygons))
        mesh.materials.append(materials[data["material"]])
        obj = bpy.data.objects.new(data["name"], mesh)
        scene.collection.objects.link(obj)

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
    assert any(d.use for d in prefs.devices), "Cycles Metal GPU was not enabled"
    cyc = scene.cycles
    cyc.device = "GPU"
    cyc.use_adaptive_sampling = False
    cyc.use_denoising = False
    cyc.max_bounces, cyc.diffuse_bounces = DEPTHS["max"], DEPTHS["diffuse"]
    cyc.glossy_bounces, cyc.transmission_bounces = DEPTHS["glossy"], DEPTHS["mirror"]
    cyc.sample_clamp_indirect = 0
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"

    # Warm-up: load or compile Metal kernels and the scene once before timing.
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    cyc.samples = 1
    scene.render.filepath = str(out_dir / "warmup.exr")
    bpy.ops.render.render(write_still=True)

    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    timings = {}
    for spp in levels:
        cyc.samples = spp
        scene.render.filepath = str(out_dir / f"{spp}.exr")
        start = time.perf_counter()
        bpy.ops.render.render(write_still=False)
        timings[str(spp)] = time.perf_counter() - start
        bpy.data.images["Render Result"].save_render(filepath=str(out_dir / f"{spp}.exr"))
        print(f"CORE_CYCLES {name} {spp} {timings[str(spp)]:.3f}", flush=True)
    timings_path.write_text(json.dumps(timings))


# ---------------------------------------------------------------------------
# Stage 3: orchestration and report
# ---------------------------------------------------------------------------

def read_rgb(oiiotool: str, exr: Path):
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(exr, oiiotool).astype("float64")


def rel_error(image, reference) -> float:
    import numpy as np

    clip = float(np.percentile(reference, 99.9))
    a, b = np.minimum(image, clip), np.minimum(reference, clip)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


class Unlicensed(RuntimeError):
    """Arnold could not check out a licence (it renders with a watermark or exits)."""


def _unlicensed(text: str) -> bool:
    return bool(re.search(r"failed authorization|watermark", text, flags=re.I))


def run(cmd, log: Path, env, attempts: int = 1) -> str:
    for attempt in range(attempts):
        with log.open("w") as stream:
            proc = subprocess.run(["/usr/bin/time", "-l", *cmd], env=env, stdout=stream, stderr=subprocess.STDOUT)
        text = log.read_text()
        if attempts > 1 and _unlicensed(text):
            if attempt + 1 == attempts:
                raise Unlicensed(f"licence checkout failed {attempts} times; see {log}")
            continue
        if proc.returncode:
            raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}); see {log}")
        return text
    raise AssertionError("unreachable")


def reusable(exr: Path, log: Path, parse) -> float | None:
    """Time of a finished earlier run (resume support), or None."""
    if not (exr.is_file() and exr.stat().st_size and log.is_file()):
        return None
    text = log.read_text()
    return None if _unlicensed(text) else parse(text)


def peak_rss(text: str) -> int | None:
    match = re.search(r"(?m)^\s*(\d+)\s+maximum resident set size", text)
    return int(match.group(1)) if match else None


def benchmark(args) -> dict:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    import silica_pipeline as pipeline

    out = Path(args.output).resolve()
    oiiotool = pipeline.find_tool("oiiotool")
    if not oiiotool:
        raise RuntimeError("oiiotool is required to read the benchmark EXRs.")
    env = dict(os.environ, BLENDER_USER_CONFIG=str(out / "blender-prefs"),
               MAYA_APP_DIR=str(out / "maya-prefs"))
    if not all((out / name / file).is_file() for name in SCENES
               for file in ("scene.ass", "mesh.json", "export.json")):
        out.mkdir(parents=True, exist_ok=True)
        with (out / "maya-export.log").open("w") as log:
            subprocess.run([args.mayapy, __file__, "--maya-export", str(out)], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    levels = [*LEVELS, REFERENCE]
    report = {
        "resolution": [WIDTH, HEIGHT], "levels": list(LEVELS), "reference_spp": REFERENCE,
        "depths": DEPTHS, "light_bsdf_samples": 1,
        "timing": {"cycles": "in-process time around bpy.ops.render.render after warm-up, Metal GPU",
                   "arnold": "log 'render done in' (excludes licence checkout and scene parse), CPU"},
        "error": "relative RMSE vs the engine's own reference, clipped at its 99.9th percentile",
        "scenes": {},
    }
    for name in SCENES:
        root = out / name
        scene_report = report["scenes"][name] = {"export": json.loads((root / "export.json").read_text()),
                                                 "engines": {}}
        refs = {}
        for engine in args.engines:
            folder = root / engine
            folder.mkdir(exist_ok=True)
            times, rss = {}, {}
            if engine == "cycles" and (folder / "timings.json").is_file() and all(
                    (folder / f"{n}.exr").is_file() for n in levels):
                times = {int(k): v for k, v in json.loads((folder / "timings.json").read_text()).items()}
                rss = {"process": peak_rss((folder / "cycles.log").read_text())}
            elif engine == "cycles":
                timings_path = folder / "timings.json"
                text = run([args.blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", __file__,
                            "--", "--cycles-worker", str(root), name, ",".join(map(str, levels)), str(folder),
                            str(timings_path)], folder / "cycles.log", env)
                times = {int(k): v for k, v in json.loads(timings_path.read_text()).items()}
                rss = {"process": peak_rss(text)}
            unavailable = None
            for spp in levels:
                if engine == "cycles":
                    continue
                exr = folder / f"{spp}.exr"
                log = folder / f"{spp}.log"
                done = reusable(exr, log, arnold_seconds)
                if done is not None:
                    times[spp] = done
                    rss[str(spp)] = peak_rss(log.read_text())
                    continue
                cmd = [args.kick, "-dw", "-i", str(root / "scene.ass"), "-o", str(exr), "-as",
                       str(math.isqrt(spp)), "-r", str(WIDTH), str(HEIGHT), "-v", "4"]
                try:
                    text = run(cmd, log, env, attempts=3)
                except Unlicensed as exc:
                    unavailable = str(exc)
                    break
                times[spp] = arnold_seconds(text)
                rss[str(spp)] = peak_rss(text)
                print(f"{name} {engine} {spp} spp: {times[spp]:.2f}s", flush=True)
            if unavailable:
                scene_report["engines"][engine] = {"unavailable": unavailable,
                                                   "seconds": {str(k): v for k, v in times.items()}}
                print(f"{name} {engine}: unavailable ({unavailable})", flush=True)
                continue
            ref = read_rgb(oiiotool, folder / f"{REFERENCE}.exr")
            refs[engine] = ref
            errors = {spp: rel_error(read_rgb(oiiotool, folder / f"{spp}.exr"), ref) for spp in LEVELS}
            scene_report["engines"][engine] = {
                "seconds": {str(k): v for k, v in times.items()}, "errors": {str(k): v for k, v in errors.items()},
                "peak_rss_bytes": rss, **summarize(errors, times, REFERENCE),
            }
        scene_report["equal_error"] = equal_error(scene_report["engines"])
        scene_report["reference_differences"] = {
            f"{a}_vs_{b}": rel_error(refs[a], refs[b]) for a in refs for b in refs if a < b
        }
    return report


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    if argv and argv[0] == "--maya-export":
        maya_export(Path(argv[1]))
        return 0
    if argv and argv[0] == "--cycles-worker":
        cycles_worker(Path(argv[1]), argv[2], [int(x) for x in argv[3].split(",")], Path(argv[4]), Path(argv[5]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--mayapy", default="/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy")
    parser.add_argument("--blender", default="/Applications/Blender 5.1.2.app/Contents/MacOS/Blender")
    parser.add_argument("--kick", default="/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
    parser.add_argument("--engines", nargs="+", choices=("cycles", "arnold"), default=["cycles", "arnold"])
    parser.add_argument("--report", default=str(PROJECT / "core-engine-benchmark.json"))
    args = parser.parse_args(argv)
    report = benchmark(args)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
