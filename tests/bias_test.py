"""mayapy (no GUI): statistical bias test of a Moldavite estimator against plain path tracing (Track R0).

Renders golden scenes as UNDENOISED final frames at equal spp for K seeds of a reference
configuration and K seeds of a candidate configuration, then runs
analyze_cycles_viewport.evaluate_estimator_bias (Welch's t per tile and channel, Bonferroni).
With no candidate overrides it is a null test (plain path tracing against plain path tracing) and must pass.

  MAYA_APP_DIR=<own copy> mayapy tests/bias_test.py --scenes lights,materials --spp 1024 --seeds 8 \\
      --width 640 --height 360 --out DIR \\
      [--candidate-env KEY=VAL ...] [--reference-env KEY=VAL ...] [--candidate-setting attr=value ...]

  --candidate-env / --reference-env  environment overrides applied to os.environ around each render of
                                      that side and restored afterwards ("KEY=" sets an empty value, "!KEY" unsets).
  --candidate-setting attr=value      attribute on the Moldavite globals node, set around each candidate render
                                      and restored afterwards (bool/int/float/string by the value's look).
  --reuse                             keep EXRs already in DIR (re-run the analysis, or resume a run).

Seeds: reference 0..K-1, candidate K..2K-1 (disjoint). Writes DIR/bias_report.json and prints a short
table. Exit code 0 = every scene passed, 1 = a scene failed or nothing could be tested, 2 = usage / error.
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


def parse_env_overrides(items) -> dict[str, str | None]:
    """['A=1', 'B=', '!C'] -> {'A': '1', 'B': '', 'C': None} (None = unset)."""
    out: dict[str, str | None] = {}
    for item in items or []:
        if item.startswith("!"):
            key, value = item[1:], None
        elif "=" in item:
            key, value = item.split("=", 1)
        else:
            raise ValueError(f"expected KEY=VAL or !KEY, got {item!r}")
        if not key or "=" in key or "\0" in key:
            raise ValueError(f"bad environment variable name in {item!r}")
        out[key] = value
    return out


def parse_settings(items) -> dict[str, object]:
    """['attr=value'] -> {'attr': parsed}: true/false -> bool, int, float, else string."""
    out: dict[str, object] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected attr=value, got {item!r}")
        attr, raw = item.split("=", 1)
        out[attr.strip()] = parse_value(raw.strip())
    return out


def parse_value(raw: str):
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


@contextlib.contextmanager
def env_overrides(overrides: dict[str, str | None]):
    """Apply overrides to os.environ, restore the previous values (or absence) afterwards."""
    saved = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _set_attr(cmds, node: str, attr: str, value):
    plug = f"{node}.{attr}"
    if isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
    else:
        cmds.setAttr(plug, value)


@contextlib.contextmanager
def node_settings(cmds, node: str, settings: dict[str, object]):
    """Set attributes on node around a render and restore them afterwards."""
    saved = {}
    try:
        for attr, value in settings.items():
            if not cmds.attributeQuery(attr, node=node, exists=True):
                raise ValueError(f"{node} has no attribute {attr!r}")
            saved[attr] = cmds.getAttr(f"{node}.{attr}")
            _set_attr(cmds, node, attr, value)
        yield
    finally:
        for attr, old in saved.items():
            _set_attr(cmds, node, attr, old)


def render_seed(silica, cmds, cam, g, path: Path, *, seed: int, spp: int, width: int, height: int):
    """One undenoised final frame at the given seed (equal spp, adaptive sampling off)."""
    cmds.setAttr(f"{g}.samplingSeed", seed)
    return silica.render_frame(str(path), width=width, height=height, spp=spp, camera=cam, adaptive=False,
                               denoise_png=False, export_aovs=False, image_format="exr")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="lights,materials")
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--seeds", type=int, default=8, help="K seeds per side (>= 4)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--candidate-env", action="append", default=[], metavar="KEY=VAL")
    ap.add_argument("--reference-env", action="append", default=[], metavar="KEY=VAL")
    ap.add_argument("--candidate-setting", action="append", default=[], metavar="attr=value")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args(argv)
    if args.seeds < 4:
        ap.error("--seeds must be at least 4")
    try:
        cand_env = parse_env_overrides(args.candidate_env)
        ref_env = parse_env_overrides(args.reference_env)
        cand_settings = parse_settings(args.candidate_setting)
    except ValueError as exc:
        ap.error(str(exc))

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    from maya import cmds

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    import silica_maya as silica

    assert str(Path(silica.__file__).resolve()).startswith(str(TREE)), (
        f"silica_maya comes from {silica.__file__}, not this tree {TREE}: fix MAYA_APP_DIR / Moldavite.mod")
    import golden_scenes as golden
    from analyze_cycles_viewport import evaluate_estimator_bias

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    unknown = [s for s in scenes if s not in golden.SCENES]
    if unknown:
        ap.error(f"unknown scenes {unknown}; choose from {sorted(golden.SCENES)}")

    oiiotool = silica._find_tool("oiiotool")
    k = args.seeds
    ref_seeds, cand_seeds = list(range(k)), list(range(k, 2 * k))
    print("CYCLES", os.environ.get("SILICA_CYCLES_DIR"), "silica_maya", silica.__file__, flush=True)
    print(f"K={k} spp={args.spp} {args.width}x{args.height} reference seeds {ref_seeds[0]}..{ref_seeds[-1]}, "
          f"candidate seeds {cand_seeds[0]}..{cand_seeds[-1]}", flush=True)
    print(f"candidate env {cand_env} settings {cand_settings}; reference env {ref_env}", flush=True)

    results = {}
    for name in scenes:
        cmds.file(new=True, force=True)
        cam = golden.SCENES[name][0](cmds, silica, out)
        g = silica.ensure_globals_node()
        prev_denoise = cmds.getAttr(f"{g}.enableDenoise")
        prev_seed = cmds.getAttr(f"{g}.samplingSeed")
        cmds.setAttr(f"{g}.enableDenoise", False)
        images = {"reference": [], "candidate": []}
        try:
            # Interleave the two sides, so slow drift (thermals, other load) hits both alike.
            for i in range(k):
                for side, seed, env, settings in (("reference", ref_seeds[i], ref_env, {}),
                                                  ("candidate", cand_seeds[i], cand_env, cand_settings)):
                    exr = out / f"{name}_{side}_s{seed}_{args.spp}.exr"
                    if not (args.reuse and exr.is_file() and exr.stat().st_size > 0):
                        with env_overrides(env), node_settings(cmds, g, settings):
                            render_seed(silica, cmds, cam, g, exr, seed=seed, spp=args.spp,
                                        width=args.width, height=args.height)
                        print("WROTE", exr, flush=True)
                    images[side].append(silica.pipeline.read_exr_pixels(exr, oiiotool))
        finally:
            cmds.setAttr(f"{g}.enableDenoise", prev_denoise)
            cmds.setAttr(f"{g}.samplingSeed", prev_seed)
        result = evaluate_estimator_bias(images["candidate"], images["reference"], grid=args.grid,
                                         alpha=args.alpha, eps=args.eps)
        results[name] = result

    report = {
        "scenes": results,
        "passed": all(r["passed"] for r in results.values()),
        "config": {"spp": args.spp, "seeds": k, "width": args.width, "height": args.height, "grid": args.grid,
                   "alpha": args.alpha, "eps": args.eps, "reference_seeds": ref_seeds, "candidate_seeds": cand_seeds,
                   "candidate_env": cand_env, "reference_env": ref_env, "candidate_settings": cand_settings,
                   "null_test": not (cand_env or cand_settings or ref_env),
                   "silica_maya": str(Path(silica.__file__).resolve())},
    }
    (out / "bias_report.json").write_text(json.dumps(report, indent=2, default=str))
    print_table(report)
    maya.standalone.uninitialize()
    return 0 if report["passed"] else 1


def print_table(report: dict) -> None:
    print(f"\n{'scene':<18}{'result':<7}{'tested':>7}{'skip':>6}{'exceed':>8}{'crit_t':>8}{'mean_ratio':>12}  worst tile (channel)")
    for name, r in report["scenes"].items():
        w = r.get("worst_tile")
        worst = (f"{tuple(w['tile'])} {w['channel']} rel_bias={w['rel_bias']:+.4%} t={w['t']} "
                 f"min_detectable={w['min_detectable_rel_bias']:.4%}") if w else (r.get("reason") or "-")
        print(f"{name:<18}{'PASS' if r['passed'] else 'FAIL':<7}{r['tiles_tested']:>7}{r['tiles_skipped']:>6}"
              f"{r['tests_exceeding']:>8}{str(r['critical_t']):>8}{str(r['overall_mean_ratio']):>12}  {worst}")
    print("OVERALL", "PASS" if report["passed"] else "FAIL", flush=True)


if __name__ == "__main__":
    sys.exit(main())
