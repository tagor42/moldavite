"""Compare fixed-seed Cycles final frames with the CPU golden EXRs. Run with mayapy.

SILICA_CYCLES_GOLDEN_UPDATE=1 writes CPU references and a retained review sheet.
SILICA_ARNOLD_REFRESH=1 refreshes the Arnold look metrics with licensed kick.
--measure N renders N times per scene and stages the report in the run directory.
--out writes cycles-golden-measure.json to the given directory. Without --out, the
timestamped report goes to --keep or /tmp. Measurement ignores both refresh switches.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from datetime import date, datetime, timezone
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir, mkdtemp
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
REPO = PROJECT.parent
# run-all-tests.zsh executes this script through runpy.run_path.
sys.path[:0] = [str(HERE), str(PROJECT / "maya_scripts")]

import arnold_reference
from golden_scenes import CYCLES_SCENES
from silica_pipeline import srgb_encode_np
from verify_cycles_final_frame import read

GOLDEN_DIR = HERE / "golden" / "cycles"
WIDTH, HEIGHT, SPP, SEED = 160, 90, 64, 17
ARNOLD_AA = 8
ARNOLD_TEST = "cycles_golden"
CPU_LIMITS = {
    "materials": 1e-5,
    "lights": 1e-5,
    "textures": 1e-5,
    "motion_dof": 1e-5,
    "instancing_curves": 1e-5,
    "silica_dome": 1e-5,
}
# Metal against the same CPU references (24 Nov 2026: Metal repeats to ~1.2e-7 but differs from the CPU
# by the values below / 2; limits are about twice the measured Metal-vs-CPU relative RMSE).
METAL_LIMITS = {
    "materials": 1.1e-3,       # measured 5.26e-4
    "lights": 2.0e-3,          # 9.73e-4
    "textures": 4.0e-4,        # 1.71e-4
    "motion_dof": 1.1e-3,      # 5.44e-4
    "instancing_curves": 5.5e-3,  # 2.65e-3
    "silica_dome": 2.0e-4,     # 8.34e-5
}
# Allowed distance from a mean RGB or luminance ratio of 1. None reports without judging.
# Measured 24 Nov 2026 (kick 7.5.4, AA 8): lights cells 0.998-1.013, silica_dome 0.96-1.003,
# materials mean RGB 1.01-1.06 with the excluded cells below, textures mean RGB 1.017-1.032 (cells
# 1.02-1.03). textures read 0.81 / 0.71 / 0.49 until the Arnold export carried the colour manager and
# stopped reusing Moldavite's unconverted .tx files (arnold_reference.EXPORT_MASK / disable_autotx).
LOOK_TOLERANCES = {
    "materials": 0.10,
    "lights": 0.03,
    "textures": 0.05,
    "silica_dome": 0.06,
}
# Zero-based (row, col), from the top left.
LOOK_EXCLUDED: dict[str, dict[tuple[int, int], str]] = {
    "materials": {
        (1, 1): "gold and glass spheres: Cycles traces caustics through glass, Arnold does not by default (0.84)",
        (1, 3): "subsurface skin and coat spheres: different SSS models (1.89)",
        (2, 3): "lower half of the skin and coat spheres (1.36)",
    },
}
NO_ARNOLD = {
    "motion_dof": "Arnold needs its own shutter and camera DOF settings for this combined fixture",
    "instancing_curves": "the bare Maya curves rely on Moldavite's strand geometry and widths",
}
REC709 = (0.2126, 0.7152, 0.0722)


def build_scene(cmds, silica, name, root, *, device):
    build, overrides = CYCLES_SCENES[name]
    cmds.file(new=True, force=True)
    g = silica.ensure_globals_node()
    for attr in ("exportAovs", "exportLightGroups", "adaptiveSampling", "enableDenoise"):
        cmds.setAttr(f"{g}.{attr}", False)
    cmds.setAttr(f"{g}.lockSamplingPattern", True)
    cmds.setAttr(f"{g}.samplingSeed", SEED)
    cmds.setAttr(f"{g}.enableMotionBlur", overrides.get("enable_motion_blur", False))
    cmds.setAttr(f"{g}.executionMode", int(device == "cpu"))
    cmds.currentTime(1, edit=True)
    return build(cmds, silica, root)


def render(camera, output, device):
    from cycles_render import render_cycles_exr

    start = perf_counter()
    path = render_cycles_exr(str(output), width=WIDTH, height=HEIGHT, spp=SPP, camera=camera,
                             denoise_png=False, export_aovs=False, export_light_groups=False,
                             adaptive=False, exec_mode="vector" if device == "cpu" else "xpu",
                             image_format="exr", keep_exr=True, write_aov_previews=False)
    return Path(path), perf_counter() - start


def rgb_tile(rgba):
    # A blank tile stands in for a missing reference. Keep mismatched sizes visible at native scale.
    tile = np.zeros((HEIGHT, WIDTH, 3))
    if rgba is not None:
        h, w = rgba[:HEIGHT, :WIDTH].shape[:2]
        tile[:h, :w] = rgba[:h, :w, :3]
    return tile


def write_png(oiiotool, path, rgb, scratch):
    rgb = srgb_encode_np(np.nan_to_num(np.clip(rgb, 0.0, 1.0)))
    h, w = rgb.shape[:2]
    pfm = scratch / "sheet.pfm"
    pfm.write_bytes(f"PF\n{w} {h}\n-1.0\n".encode() + rgb[::-1].astype("<f4").tobytes())
    try:
        subprocess.run([oiiotool, str(pfm), "-d", "uint8", "-o", str(path)], check=True, capture_output=True)
    finally:
        pfm.unlink()


def keep_failure(oiiotool, name, out, image, reference, scratch):
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    failed = GOLDEN_DIR / f"{name}.failed.exr"
    shutil.copyfile(out, failed)
    diff = None
    if reference is not None and reference.shape == image.shape:
        delta = np.abs(image - reference)
        # Show alpha differences in all three display channels.
        diff = 10 * np.maximum(delta[:, :, :3], delta[:, :, 3:4])
    write_png(oiiotool, failed.with_suffix(".png"),
              np.hstack((rgb_tile(reference), rgb_tile(image), rgb_tile(diff))), scratch)
    return failed


def read_rgba(oiiotool: str, exr: Path, *, scratch: Path | None = None) -> np.ndarray:
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(exr, oiiotool, ("R", "G", "B", "A"), directory=scratch).astype(np.float64)


def compare(image: np.ndarray, reference: np.ndarray) -> float:
    clip = max(1e-6, float(np.percentile(reference[:, :, :3], 99.9)))
    a, b = np.minimum(image, clip), np.minimum(reference, clip)
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b)))


def check_golden(name, image, reference, device):
    if reference is None:
        golden = GOLDEN_DIR / f"{name}.exr"
        return (f"{name}: missing {golden}. "
                "Write CPU references with SILICA_CYCLES_GOLDEN_UPDATE=1 mayapy tests/verify_cycles_golden.py")
    if image.shape != (HEIGHT, WIDTH, 4) or reference.shape != image.shape:
        return f"{name}: render shape {image.shape}, reference {reference.shape}, expected {(HEIGHT, WIDTH, 4)}"
    if not np.isfinite(image).all() or not np.isfinite(reference).all():
        return f"{name}: non-finite pixels in render or reference"
    error = compare(image, reference)
    limit = (CPU_LIMITS if device == "cpu" else METAL_LIMITS)[name]
    detail = "report only" if limit is None else f"limit {limit:.3e}"
    print(f"{name}: {device} relative RMSE {error:.3e} ({detail})")
    if limit is not None and error > limit:
        return f"{name}: {device} relative RMSE {error:.3e} > {limit:.3e}"
    return None


def review_directory(root, keep):
    if keep and not root.is_relative_to(REPO):
        return root
    temp = Path(gettempdir()).resolve()
    # Keep the sheet available after cleanup, even if TMPDIR or --keep points into the repo.
    return Path(mkdtemp(prefix="silica-cycles-review-", dir="/tmp" if temp.is_relative_to(REPO) else temp))


def update_references(oiiotool, renders, rows, root, keep):
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    # Convert the whole set before replacing any of the old files.
    with TemporaryDirectory(dir=GOLDEN_DIR) as staged:
        staged = Path(staged)
        for name, out in renders.items():
            subprocess.run([oiiotool, str(out), "--ch", "R,G,B,A", "-d", "float", "--compression", "zip",
                            "-o", str(staged / f"{name}.exr")], check=True, capture_output=True)
        sheet = review_directory(root, keep) / "cycles-golden-review.png"
        write_png(oiiotool, sheet, np.vstack(rows), root)
        for name in renders:
            ref = f"{name}.exr"
            (staged / ref).replace(GOLDEN_DIR / ref)
    print(f"Wrote {len(renders)} CPU references to {GOLDEN_DIR}")
    print(f"Review sheet (old | new, top to bottom: {', '.join(renders)}): {sheet}")


def measure_scene(oiiotool, camera, root, device, count):
    images, seconds = [], []
    for i in range(count):
        out, elapsed = render(camera, root / f"run-{i + 1}.exr", device)
        image = read_rgba(oiiotool, out)
        assert image.shape == (HEIGHT, WIDTH, 4) and np.isfinite(image).all(), f"Invalid render: {out}"
        images.append(image)
        seconds.append(elapsed)
    max_abs, max_rmse = None, None
    # Earlier runs are the references for the asymmetric, clipped relative RMSE.
    for reference, image in combinations(images, 2):
        max_abs = max(max_abs or 0.0, float(np.abs(image - reference).max()))
        max_rmse = max(max_rmse or 0.0, compare(image, reference))
    return {"max_abs_difference": max_abs, "max_relative_rmse": max_rmse, "seconds": seconds}


def in_repository(path):
    resolved = path.resolve()
    if resolved.is_relative_to(REPO):
        return True
    # Maya hosts can have case-insensitive filesystems, where lexical paths may differ.
    return any(parent.exists() and parent.samefile(REPO) for parent in (resolved, *resolved.parents))


def measurement_output(args, parser):
    for flag, directory in (("--out", args.out), ("--keep", args.keep)):
        if directory is not None and in_repository(directory):
            parser.error(f"{flag} must point outside the repository for --measure: {directory}")
    if args.out is not None:
        output = args.out.resolve() / "cycles-golden-measure.json"
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = args.keep.resolve() if args.keep is not None else Path("/tmp")
        output = directory / f"silica-cycles-golden-measure-{timestamp}.json"
    if in_repository(output):
        parser.error(f"--measure report must be outside the repository: {output}")
    return output


def look_metrics(image):
    rgb = image[:, :, :3]
    luma = rgb @ REC709
    # Split all pixels into four rows and columns, starting at the top left.
    grid = [[float(cell.mean()) for cell in np.array_split(row, 4, axis=1)] for row in np.array_split(luma, 4)]
    return {"mean_rgb": rgb.mean(axis=(0, 1)).tolist(), "luminance_grid": grid}


def look_ratio(actual, expected):
    if expected != 0:
        return actual / expected
    return None if actual == 0 else float("inf")


def report_look(name, actual, expected):
    def display(ratio):
        return "n/a (both zero)" if ratio is None else f"{ratio:.6g}"

    limit = LOOK_TOLERANCES[name]

    def outside_tolerance(ratio):
        return limit is not None and ratio is not None and not (1 - limit <= ratio <= 1 + limit)

    detail = "report only" if limit is None else f"tolerance {limit:.3g}"
    rgb = [look_ratio(a, b) for a, b in zip(actual["mean_rgb"], expected["mean_rgb"], strict=True)]
    print(f"{name}: Cycles/Arnold mean RGB {', '.join(map(display, rgb))} ({detail})")
    failures = [f"{name}: Cycles/Arnold mean {channel} ratio {display(ratio)}, outside 1 ± {limit:.3g}"
                for channel, ratio in zip("RGB", rgb, strict=True) if outside_tolerance(ratio)]
    excluded = LOOK_EXCLUDED.get(name, {})
    for row, (actual_row, expected_row) in enumerate(zip(actual["luminance_grid"], expected["luminance_grid"], strict=True)):
        for col, (a, b) in enumerate(zip(actual_row, expected_row, strict=True)):
            ratio = look_ratio(a, b)
            cell = f"{name}: Cycles/Arnold luminance ({row}, {col}) {display(ratio)}"
            if (row, col) in excluded:
                print(f"{cell} (excluded: {excluded[row, col]})")
            else:
                print(cell)
                if outside_tolerance(ratio):
                    failures.append(f"{cell}, outside 1 ± {limit:.3g}")
    return failures


def arnold_depths(silica):
    from cycles_render import integrator_settings

    # Read the same silicaGlobals values as the final-frame export, with its adaptive override.
    bounces = integrator_settings({**silica.read_render_settings(), "adaptive": False})
    return {
        "diffuse_depth": bounces["max_diffuse_bounce"],
        "specular_depth": bounces["max_glossy_bounce"],  # Both cap glossy/specular reflections.
        "transmission_depth": bounces["max_transmission_bounce"],  # Cycles combines glossy and mirror for refraction.
        "total_depth": bounces["max_bounce"],
    }


def render_arnold(cmds, name, camera, root, oiiotool, kick, *, depths):
    if name == "silica_dome":
        # The golden frame uses a Moldavite ambient-light dome. ASS needs Arnold's native equivalent.
        dome, = cmds.ls(type="ambientLight", long=True)
        arnold_reference.replace_with_arnold_dome(cmds, dome)
    shape, = cmds.listRelatives(camera, shapes=True, type="camera", fullPath=True)
    out = arnold_reference.export_and_render_ass(cmds, shape, root, width=WIDTH, height=HEIGHT, aa=ARNOLD_AA,
                                                 kick=kick, **depths)
    rgb = read(oiiotool, out, "R,G,B")
    assert rgb.shape == (HEIGHT, WIDTH, 3) and np.isfinite(rgb).all(), f"Invalid Arnold render: {out}"
    return look_metrics(rgb)


def arnold_baseline(args, kick):
    if args.measure is not None:
        return False, {}
    if args.device == "metal":
        print("SKIP Arnold look comparison (CPU Cycles only)")
    elif kick is None:
        print(f"SKIP Arnold look comparison (kick unavailable: {args.kick})")
    elif arnold_reference.refresh_requested():
        return True, {}
    else:
        cases = CYCLES_SCENES.keys() - NO_ARNOLD.keys()
        return False, arnold_reference.load(ARNOLD_TEST, required_cases=cases, refresh_script=Path(__file__).stem)
    return False, {}


def verify(cmds, silica, root, args, *, measure_output):
    kick = shutil.which(args.kick)
    if kick is not None:
        kick = str(Path(kick).resolve())
    refresh, arnold_cases = arnold_baseline(args, kick)
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    failures, rows = [], []
    renders, measurements, depths_by_scene = {}, {}, {}
    for name in CYCLES_SCENES:
        scene_dir = root / name
        scene_dir.mkdir()
        camera = build_scene(cmds, silica, name, scene_dir, device=args.device)
        if args.measure is not None:
            measurements[name] = measure_scene(oiiotool, camera, scene_dir, args.device, args.measure)
            continue

        if refresh and name not in NO_ARNOLD:
            depths_by_scene[name] = arnold_depths(silica)
        out, _ = render(camera, scene_dir / "cycles.exr", args.device)
        if name == "textures":
            sidecars = list(scene_dir.glob("*.tx"))
            assert not sidecars, f"Cycles wrote .tx files beside the source texture: {sidecars}"
        image = read_rgba(oiiotool, out)
        golden = GOLDEN_DIR / f"{name}.exr"
        reference = read_rgba(oiiotool, golden, scratch=scene_dir) if golden.is_file() else None
        if args.update:
            assert image.shape == (HEIGHT, WIDTH, 4) and np.isfinite(image).all(), f"Invalid render: {out}"
            rows.append(np.hstack((rgb_tile(reference), rgb_tile(image))))
            renders[name] = out
        else:
            error = check_golden(name, image, reference, args.device)
            if error:
                failed = keep_failure(oiiotool, name, out, image, reference, scene_dir)
                failures.append(f"{error} (render kept at {failed})")

        if (refresh or arnold_cases) and name in NO_ARNOLD:
            print(f"{name}: excluded from Arnold look comparison ({NO_ARNOLD[name]})")
        elif refresh:
            arnold_cases[name] = render_arnold(cmds, name, camera, scene_dir, oiiotool, kick,
                                              depths=depths_by_scene[name])
        elif name in arnold_cases and image.shape == (HEIGHT, WIDTH, 4) and np.isfinite(image).all():
            failures.extend(report_look(name, look_metrics(image), arnold_cases[name]))

    if args.measure is not None:
        payload = {"device": args.device, "size": [WIDTH, HEIGHT], "spp": SPP, "seed": SEED,
                   "mtoa_loaded": True, "runs": args.measure, "scenes": measurements}
        report = json.dumps(payload, indent=2, allow_nan=False)
        staged = root / "cycles-golden-measure.json"
        staged.write_text(report + "\n", encoding="utf-8")
        measure_output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=measure_output.parent) as temp:
            copy = Path(temp) / staged.name
            shutil.copyfile(staged, copy)
            copy.replace(measure_output)
        print(report)
        print(f"Wrote {measure_output}")
        return
    if refresh:
        meta = arnold_reference.refresh_metadata(Path(__file__).stem, kick, cmds, date.today().isoformat())
        arnold_reference.store(ARNOLD_TEST, arnold_cases,
                               {**meta, "size": [WIDTH, HEIGHT], "arnold_aa": ARNOLD_AA,
                                "arnold_depths": depths_by_scene})
        print(f"Stored Arnold metrics for {', '.join(arnold_cases)} in {arnold_reference.REFERENCE_PATH}")
    if args.update:
        update_references(oiiotool, renders, rows, root, args.keep)
    assert not failures, "Cycles golden checks failed:\n  " + "\n  ".join(failures)
    print(f"PASS Cycles golden images ({args.device})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "both"), default="both",
                        help="both (default): the CPU references, then Metal against them at METAL_LIMITS")
    parser.add_argument("--measure", type=int, metavar="N", help="measure N repeated renders per scene")
    parser.add_argument("--out", type=Path, help="directory for the measurement JSON")
    parser.add_argument("--keep", type=Path, help="parent directory for retained fixtures and renders")
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK") or shutil.which("kick")
                        or "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick", help="Arnold kick executable")
    # The suite runner leaves the script's path in argv for runpy.
    if sys.argv[1:2] == [__file__]:
        del sys.argv[1]
    args = parser.parse_args()
    if args.measure is not None and args.measure < 1:
        parser.error("--measure requires at least one render")
    measure_output = measurement_output(args, parser) if args.measure is not None else None
    args.update = args.measure is None and os.environ.get("SILICA_CYCLES_GOLDEN_UPDATE") == "1"
    if (args.update or args.measure is not None) and args.device == "both":
        args.device = "cpu"  # references and measurements are per device; update writes the CPU ones
    if args.update and args.device != "cpu":
        parser.error("SILICA_CYCLES_GOLDEN_UPDATE=1 requires --device cpu")

    with ExitStack() as stack:
        if args.keep:
            keep = args.keep.resolve()
            keep.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="silica-cycles-golden-", dir=keep))
            print(f"Cycles golden verification files: {root}")
        else:
            base = "/tmp" if args.measure is not None else None
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-cycles-golden-", dir=base)))
        os.environ["MAYA_APP_DIR"] = str(root / "prefs")
        import maya.standalone

        maya.standalone.initialize(name="python")
        stack.callback(maya.standalone.uninitialize)
        from maya import cmds
        import silica_maya as silica

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        try:
            cmds.loadPlugin("mtoa", quiet=True)
        except RuntimeError as exc:
            raise RuntimeError(f"Cycles golden fixtures require MtoA (mtoa) for aiExposure and aiNormalize: {exc}") from exc
        (root / "workspace.mel").write_text('workspace -fr "sourceImages" "sourceimages";\n')
        cmds.workspace(str(root), openWorkspace=True)
        devices = ("cpu", "metal") if args.device == "both" else (args.device,)
        for device in devices:
            args.device = device
            device_root = root / device if len(devices) > 1 else root
            device_root.mkdir(exist_ok=True)
            verify(cmds, silica, device_root, args, measure_output=measure_output)


if __name__ == "__main__":
    main()
