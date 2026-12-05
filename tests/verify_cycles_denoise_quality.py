"""Verify final-frame Cycles OIDN against a 1024 spp reference.

Run with mayapy. By default the test builds a small scene with a textured backdrop, soft area
light and glossy sphere. Pass --scene to open a character scene copy. Crops are top-left,
end-exclusive pixel coordinates. --baseline-dir expects 16spp/shot.denoised.exr and
64spp/shot.denoised.exr. Use --baseline-16 and --baseline-64 for other names.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))  # runpy does not add the script directory
from verify_cycles_final_frame import H, W, build_scene, read  # noqa: E402

SAMPLES = (16, 64)
SEED = 173


def crop_arg(text):
    try:
        x0, y0, x1, y1 = map(int, text.split(","))
        return x0, y0, x1, y1
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use x0,y0,x1,y1") from exc


def size_arg(text):
    try:
        width, height = map(int, text.lower().split("x"))
        if width > 0 and height > 0:
            return width, height
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use WIDTHxHEIGHT with positive dimensions")


def arguments(argv):
    env = os.environ
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=env.get("SILICA_DENOISE_SCENE"))
    parser.add_argument("--camera", default=env.get("SILICA_DENOISE_CAMERA"))
    parser.add_argument("--frame", type=float, default=env.get("SILICA_DENOISE_FRAME"))
    parser.add_argument("--size", type=size_arg, default=env.get("SILICA_DENOISE_SIZE"))
    parser.add_argument("--crop", action="append", type=crop_arg, help="x0,y0,x1,y1, repeatable")
    parser.add_argument("--output-dir", type=Path, default=env.get("SILICA_DENOISE_OUTPUT_DIR"))
    parser.add_argument("--baseline-dir", type=Path, default=env.get("SILICA_DENOISE_BASELINE_DIR"))
    for spp in SAMPLES:
        parser.add_argument(f"--baseline-{spp}", type=Path, default=env.get(f"SILICA_DENOISE_BASELINE_{spp}"))
    args = parser.parse_args(argv)
    if args.crop is None:
        args.crop = [crop_arg(value) for value in env.get("SILICA_DENOISE_CROPS", "").split() if value]
    return args


def relative_error(image, reference):
    """Relative linear RGB RMSE clipped at the reference's 99.9th percentile."""
    clip = np.percentile(reference, 99.9)
    clipped = np.minimum(reference, clip)
    denominator = np.linalg.norm(clipped)
    return float(np.linalg.norm(np.minimum(image, clip) - clipped) / denominator) if denominator else None


def measure(raw, denoised, reference, regions, old, display):
    delta = None
    if old is not None:
        delta = np.abs(display(old).astype(np.int16) - display(denoised).astype(np.int16))
    results = {}
    for name, (x0, y0, x1, y1) in regions.items():
        window = np.s_[y0:y1, x0:x1]
        ref = reference[window]
        result = {"raw_error": relative_error(raw[window], ref),
                  "denoised_error": relative_error(denoised[window], ref)}
        if old is not None:
            result.update(baseline_error=relative_error(old[window], ref),
                          display_pixels_differing_gt_one=float(np.any(delta[window] > 1, axis=2).mean()))
        results[name] = result
    return results


def verify(args, root):
    from maya import cmds
    import cycles_render
    import silica_maya as silica
    import silica_pipeline as pipeline

    if cycles_render.find_install() is None:
        print("SKIP Cycles denoise quality: silica-cycles-render is not built")
        return
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    if args.scene:
        cmds.file(str(args.scene.resolve()), open=True, force=True, prompt=False)
        camera = args.camera or silica.resolve_render_camera()
        default_size = tuple(cmds.getAttr(f"defaultResolution.{axis}") for axis in ("width", "height"))
    else:
        built_camera = build_scene(cmds, silica, root)
        camera = args.camera or built_camera
        cmds.setAttr("HeroMtl.specularRoughness", 0.28)
        # Give the area key the soft shadows and glossy reflections to itself.
        for name in ("Sun", "Fill", "Panel"):
            cmds.setAttr(f"{name}.visibility", False)
        default_size = W, H
    if args.frame is not None:
        cmds.currentTime(args.frame, edit=True)
    width, height = args.size or default_size
    regions = {"full_frame": (0, 0, width, height)}
    for crop in args.crop:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Crop {crop} is outside {width}x{height}")
        regions[",".join(map(str, crop))] = crop

    node = silica.ensure_globals_node()
    for attr, value in (("samplingSeed", SEED), ("lockSamplingPattern", True), ("enableMotionBlur", False),
                        ("renderTimeLimitSeconds", 0), ("oidnDevice", 0), ("oidnQuality", 0),
                        ("oidnUseAovs", True), ("oidnCleanAux", True), ("denoiseMix", 100)):
        cmds.setAttr(f"{node}.{attr}", value)
    cfg = silica.read_render_settings()
    display_settings = {key: cfg[key] for key in ("tonemap", "exposure", "gamma")}

    def display(pixels):
        return pipeline.display_rgb8_np(pixels.astype(np.float32), postfx=None, **display_settings)

    def render(spp, denoise):
        path = root / f"{spp}spp" / "shot.exr"
        cycles_render.render_cycles_exr(str(path), width=width, height=height, spp=spp, camera=camera,
                                        denoise_png=denoise, export_aovs=False, export_light_groups=False,
                                        keep_exr=True, image_format="exr", adaptive=False)
        return path

    def pixels(path):
        assert path.is_file(), f"Missing EXR: {path}"
        rgb = read(oiiotool, path, "R,G,B")
        assert rgb.shape == (height, width, 3) and np.all(np.isfinite(rgb)), path
        return rgb

    reference = render(1024, False)
    assert not pipeline.denoised_exr_path(reference).exists(), reference
    ref = pixels(reference)
    report = {"scene": str(args.scene) if args.scene else "built-in", "camera": camera,
              "frame": cmds.currentTime(query=True), "seed": SEED, "size": [width, height],
              "reference": str(reference), "display": display_settings, "samples": {}}
    failures = []
    for spp in SAMPLES:
        raw = render(spp, True)
        denoised = pipeline.denoised_exr_path(raw)
        baseline = getattr(args, f"baseline_{spp}")
        if baseline is None and args.baseline_dir:
            baseline = args.baseline_dir / f"{spp}spp" / "shot.denoised.exr"
        measurements = measure(pixels(raw), pixels(denoised), ref, regions,
                               pixels(baseline) if baseline else None, display)
        report["samples"][str(spp)] = {"raw": str(raw), "denoised": str(denoised),
                                       "baseline": str(baseline) if baseline else None,
                                       "errors": measurements}
        full = measurements["full_frame"]
        if (full["raw_error"] is None or full["denoised_error"] is None
                or full["denoised_error"] >= 0.85 * full["raw_error"]):
            failures.append(f"{spp} spp: raw {full['raw_error']}, denoised {full['denoised_error']}")
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
    assert not failures, "Denoised error must be under 85% of raw error: " + ", ".join(failures)
    print("PASS Cycles denoise quality")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == [__file__]:
        argv = argv[1:]
    args = arguments(argv)
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-denoise-quality-") as tmp:
        root = args.output_dir.resolve() if args.output_dir else Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        import maya.standalone

        maya.standalone.initialize(name="python")
        try:
            verify(args, root)
        finally:
            maya.standalone.uninitialize()
