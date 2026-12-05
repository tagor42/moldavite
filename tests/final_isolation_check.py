"""mayapy (no GUI, needs Metal): Track R final-frame isolation check (stage R1).

Renders the golden scenes as final frames (640x360, 64 spp, fixed seed, denoise off, adaptive off) twice
in the same Maya process:
  clean     every viewport-only variable removed from os.environ,
  polluted  every viewport-only variable set (SILICA_METALFX_DEFORM_AOV=1, SILICA_RESTIR_RIS_M=8,
            CYCLES_HYDRA_RESOLUTION_DIVIDER=2, ...), as a Maya whose viewport has every feature on.
and compares the two images per scene. A final frame must not depend on viewport state, so the images must
agree within the Metal noise floor (Metal renders are not bit-identical run to run: max ~2e-4). PASS when the
max absolute difference of every scene is <= --tolerance (default 1e-3).

  MAYA_APP_DIR=<own copy> mayapy tests/final_isolation_check.py --out DIR [--scenes lights,materials]
      [--spp 64] [--width 640] [--height 360] [--seed 0] [--tolerance 1e-3] [--reuse] [--noise-control]
      [--unsanitized]

  --noise-control  also renders the clean side a second time and reports clean-vs-clean2 (the run-to-run
                   noise floor), so a pass or a fail can be read against it.
  --unsanitized    sensitivity test, not a gate: disables cycles_render.sanitize_final_env for the polluted
                   render, so the viewport variables reach the driver. A scene whose final frame depends
                   on them FAILS here; if every scene still passes, the variables do not change these
                   scenes' final frames (the check could not have caught a leak with them).
  --reuse          keep EXRs already in DIR.

Writes DIR/final_isolation_report.json. Exit code 0 = every scene within tolerance, 1 = a scene differs or
nothing could be tested, 2 = usage / error. Modelled on proto1204/ris/ris_final.py and tests/bias_test.py.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

# Listed here on purpose (not imported from cycles_render): the check must not depend on the code under test.
VIEWPORT_PREFIXES = ("SILICA_RESTIR_", "SILICA_NRC_", "SILICA_WAVEFRONT_", "SILICA_METALFX_DEFORM_",
                     "SILICA_METALFX_NAV_", "SILICA_VIEWPORT_")
VIEWPORT_KEYS = ("CYCLES_HYDRA_RESOLUTION_DIVIDER", "CYCLES_HYDRA_PIXEL_SIZE", "CYCLES_HYDRA_AUTO_TILE",
                 "CYCLES_HYDRA_TIMING_LOG", "CYCLES_HYDRA_SNAPSHOT_DIR", "SILICA_CYCLES_OCIO_CONFIG",
                 "SILICA_VP_CONCURRENT_STATES_MAX", "SILICA_TX_CACHE", "SILICA_TX_JOBS", "SILICA_VP_MESH_COMPACT",
                 "SILICA_VP_VP2_TEXTURE_MAX")
POLLUTION = {
    "SILICA_METALFX_DEFORM_AOV": "1",
    "SILICA_METALFX_NAV_UPSCALE": "2",
    "SILICA_RESTIR_RIS_M": "8",
    "SILICA_RESTIR_REUSE": "1",
    "SILICA_NRC_ENABLE": "1",
    "SILICA_WAVEFRONT_OPT": "1",
    "SILICA_VIEWPORT_ZERO_COPY": "1",
    "CYCLES_HYDRA_RESOLUTION_DIVIDER": "2",
    "CYCLES_HYDRA_PIXEL_SIZE": "2",
    "CYCLES_HYDRA_AUTO_TILE": "1",
    "CYCLES_HYDRA_TIMING_LOG": "/tmp/final_isolation_viewport_timing.jsonl",
    "CYCLES_HYDRA_SNAPSHOT_DIR": "/tmp/final_isolation_viewport_snapshots",
    "SILICA_VP_CONCURRENT_STATES_MAX": "1048576",
    "SILICA_TX_CACHE": "/tmp/final_isolation_tx_cache",
    "SILICA_TX_JOBS": "4",
    "SILICA_VP_MESH_COMPACT": "0",
    "SILICA_VP_VP2_TEXTURE_MAX": "64",
}


def viewport_names(environ) -> list[str]:
    return sorted(k for k in environ if k in VIEWPORT_KEYS or k.startswith(VIEWPORT_PREFIXES))


@contextlib.contextmanager
def environment(clean: bool):
    """os.environ without any viewport variable (clean) or with POLLUTION set; restored afterwards."""
    saved = dict(os.environ)
    try:
        for name in viewport_names(os.environ):
            os.environ.pop(name, None)
        if not clean:
            os.environ.update(POLLUTION)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def compare_images(a, b) -> dict:
    """Max and mean absolute difference of two (H, W, C) float images."""
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)], "max_abs": float("inf"), "mean_abs": float("inf")}
    diff = np.abs(a - b)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    return {"max_abs": float(diff.max()) if finite else float("inf"), "mean_abs": float(diff.mean()) if finite else float("inf"),
            "mean_value": float(a.mean()) if finite else None, "finite": finite}


def render_final(silica, cmds, cam, g, path: Path, *, seed: int, spp: int, width: int, height: int):
    cmds.setAttr(f"{g}.samplingSeed", seed)
    return silica.render_frame(str(path), width=width, height=height, spp=spp, camera=cam, adaptive=False,
                               denoise_png=False, export_aovs=False, image_format="exr")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="lights,materials")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--noise-control", action="store_true")
    ap.add_argument("--unsanitized", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    from maya import cmds

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    import silica_maya as silica

    assert str(Path(silica.__file__).resolve()).startswith(str(TREE)), (
        f"silica_maya comes from {silica.__file__}, not this tree {TREE}: fix MAYA_APP_DIR / Moldavite.mod")
    import cycles_render
    import golden_scenes as golden

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    unknown = [s for s in scenes if s not in golden.SCENES]
    if unknown:
        ap.error(f"unknown scenes {unknown}; choose from {sorted(golden.SCENES)}")
    oiiotool = silica._find_tool("oiiotool")
    print("CYCLES", os.environ.get("SILICA_CYCLES_DIR"), "silica_maya", silica.__file__, flush=True)
    print(f"{args.width}x{args.height} spp={args.spp} seed={args.seed} tolerance={args.tolerance} "
          f"unsanitized={args.unsanitized}", flush=True)

    def sides():
        yield "clean", True, False
        yield "polluted", False, args.unsanitized
        if args.noise_control:
            yield "clean2", True, False

    results = {}
    for name in scenes:
        cmds.file(new=True, force=True)
        cam = golden.SCENES[name][0](cmds, silica, out)
        g = silica.ensure_globals_node()
        prev = {attr: cmds.getAttr(f"{g}.{attr}") for attr in ("enableDenoise", "samplingSeed")}
        cmds.setAttr(f"{g}.enableDenoise", False)
        images = {}
        try:
            for side, clean, unsanitized in sides():
                exr = out / f"{name}_{side}_s{args.seed}_{args.spp}.exr"
                if not (args.reuse and exr.is_file() and exr.stat().st_size > 0):
                    with environment(clean):
                        if not clean:
                            assert os.environ.get("SILICA_METALFX_DEFORM_AOV") == "1"
                        else:
                            assert not viewport_names(os.environ), viewport_names(os.environ)
                        patch = (unsanitized and not clean)
                        original = cycles_render.sanitize_final_env
                        if patch:
                            cycles_render.sanitize_final_env = lambda env: dict(env)
                        try:
                            render_final(silica, cmds, cam, g, exr, seed=args.seed, spp=args.spp,
                                         width=args.width, height=args.height)
                        finally:
                            cycles_render.sanitize_final_env = original
                    print("WROTE", exr, flush=True)
                images[side] = silica.pipeline.read_exr_pixels(exr, oiiotool)
        finally:
            for attr, value in prev.items():
                cmds.setAttr(f"{g}.{attr}", value)
        entry = {"clean_vs_polluted": compare_images(images["clean"], images["polluted"])}
        if "clean2" in images:
            entry["clean_vs_clean2"] = compare_images(images["clean"], images["clean2"])
        entry["passed"] = entry["clean_vs_polluted"]["max_abs"] <= args.tolerance
        results[name] = entry

    report = {
        "scenes": results,
        "passed": bool(results) and all(r["passed"] for r in results.values()),
        "config": {"spp": args.spp, "seed": args.seed, "width": args.width, "height": args.height,
                   "tolerance": args.tolerance, "pollution": POLLUTION, "unsanitized": args.unsanitized,
                   "silica_maya": str(Path(silica.__file__).resolve())},
    }
    (out / "final_isolation_report.json").write_text(json.dumps(report, indent=2, default=str))
    print_table(report)
    maya.standalone.uninitialize()
    return 0 if report["passed"] else 1


def print_table(report: dict) -> None:
    tolerance = report["config"]["tolerance"]
    print(f"\n{'scene':<18}{'result':<7}{'max_abs':>12}{'mean_abs':>12}{'  (clean vs clean2 max / mean)':>34}")
    for name, r in report["scenes"].items():
        d = r["clean_vs_polluted"]
        control = r.get("clean_vs_clean2")
        ctl = f"{control['max_abs']:.3e} / {control['mean_abs']:.3e}" if control else "-"
        print(f"{name:<18}{'PASS' if r['passed'] else 'FAIL':<7}{d['max_abs']:>12.3e}{d['mean_abs']:>12.3e}{ctl:>34}")
    print(f"OVERALL {'PASS' if report['passed'] else 'FAIL'} (max abs difference <= {tolerance:g})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
