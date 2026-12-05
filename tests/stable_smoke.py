"""Smoke test for a Moldavite stable release.

stable-channel.zsh runs it before it points the user's Maya at a new release, with a copy of the
user's preferences whose Moldavite.mod already points at that release. It checks that:
- Maya loads Moldavite's scripts and Cycles from the release, not from the development tree;
- a small final frame renders on the default device (Metal) with the default denoiser (OIDN);
- the image is finite, lit and not flat.

Run with mayapy:
  MAYA_APP_DIR=<prefs copy> mayapy tests/stable_smoke.py <release root>
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def build_scene(cmds) -> str:
    cmds.file(new=True, force=True)
    cmds.polyPlane(name="ground", w=12, h=12)
    ball = cmds.polySphere(name="ball", r=1.0)[0]
    cmds.setAttr(f"{ball}.translateY", 1.0)
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name="ball_mat")
    cmds.setAttr(f"{shader}.baseColor", 0.7, 0.2, 0.15, type="double3")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ball_sg")
    cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
    cmds.sets(ball, e=True, forceElement=group)
    sun = cmds.directionalLight(name="sun", intensity=2.0)
    cmds.setAttr(f"{cmds.listRelatives(sun, parent=True)[0]}.rotate", -45.0, 30.0, 0.0, type="double3")
    camera = cmds.camera(name="smoke_cam")[0]
    cmds.setAttr(f"{camera}.translate", 0.0, 2.0, 7.0, type="double3")
    cmds.setAttr(f"{camera}.rotate", -10.0, 0.0, 0.0, type="double3")
    return camera


def main() -> int:
    release = Path(sys.argv[1]).resolve()
    import maya.standalone

    maya.standalone.initialize(name="python")
    import numpy as np
    from maya import cmds

    import silica_maya
    import silica_pipeline as pipeline

    failures = []
    scripts = Path(silica_maya.__file__).resolve()
    if release not in scripts.parents:
        failures.append(f"silica_maya loaded from {scripts}, not from the release {release}")
    cycles_dir = Path(os.environ.get("SILICA_CYCLES_DIR", "")).resolve()
    if cycles_dir != release / "cycles":
        failures.append(f"SILICA_CYCLES_DIR is {cycles_dir}, not {release / 'cycles'}")

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    camera = build_scene(cmds)
    globals_node = silica_maya.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.enableDenoise", True)
    settings = silica_maya.read_render_settings()
    oiiotool = pipeline.find_tool("oiiotool")
    with tempfile.TemporaryDirectory(prefix="silica-stable-smoke-") as tmp:
        frame = silica_maya.render_frame(
            output_exr=str(Path(tmp) / "smoke.exr"), width=320, height=180, spp=16,
            camera=camera, denoise_png=True, write_preview=False,
        )
        denoised = pipeline.denoised_exr_path(frame)
        image = pipeline.read_exr_pixels(denoised if Path(denoised).is_file() else frame, oiiotool)
        if not Path(denoised).is_file():
            failures.append(f"no denoised image next to {frame} (denoiser {settings.get('final_denoiser')})")
    rgb = np.asarray(image)[..., :3]
    if not np.isfinite(rgb).all():
        failures.append("the frame has NaN or Inf pixels")
    mean, spread = float(rgb.mean()), float(rgb.std())
    if mean < 0.01:
        failures.append(f"the frame is black (mean {mean:.4f})")
    if spread < 0.005:
        failures.append(f"the frame is flat (std {spread:.4f})")
    for failure in failures:
        print(f"FAIL {failure}", flush=True)
    if failures:
        # An exception, not SystemExit: mayapy can exit zero after maya.standalone.
        raise RuntimeError(f"{len(failures)} stable smoke check(s) failed")
    print(f"PASS stable smoke: release {release.name}, Cycles {cycles_dir}, "
          f"denoiser {settings.get('final_denoiser')}, mean {mean:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - make any failure a non-zero exit
        print(f"FAIL {type(exc).__name__}: {exc}", flush=True)
        os._exit(1)
