"""Compare a textured Moldavite dome with Arnold using stored measurements. Run with mayapy.

SILICA_ARNOLD_REFRESH=1 renders the reference with licensed kick and stores its metrics.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import threading
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "maya_scripts"), str(PROJECT / "tests")]

import arnold_reference
from verify_cycles_final_frame import read
from verify_cycles_light_export import add_string, export

SIZE, SPP, SEED = 192, 64, 17
ARNOLD_AA = 8
REFERENCE, CASE = "cycles_silica_dome", "rotated_hdr"
DOME_ROTATION = (15, 70, 0)
INTENSITY, EXPOSURE = 1.5, 0.5
SPOT_U, SPOT_V = 0.435, 0.30
CAMERA_PITCH, CAMERA_YAW = -7, -115
# Measured 24 Nov 2026 (CPU Cycles, fixed seed, against licensed kick): spot 0.014 px, lit side
# 0.09 deg, sky 0.9996, sphere 1.0038, floor 1.0023 of Arnold's.
SPOT_TOL_PX, ANGLE_TOL_DEG = 1.0, 2.0
BACKGROUND_REL_TOL, SPHERE_REL_TOL = 0.03, 0.05
# The lit floor measures how strongly the dome lights the scene. The sky ratio alone cannot: until
# 24 Nov 2026 hdCycles applied a dome's strength twice to lighting and once to camera rays (2.0x at
# this test's intensity 1.5, exposure 0.5; exact at strength 1).
FLOOR_REL_TOL = 0.03
FLOOR_ROWS, FLOOR_COLS = (int(0.78 * SIZE), int(0.99 * SIZE)), (int(0.03 * SIZE), int(0.31 * SIZE))


def write_hdr(oiiotool, path, gain=1.0):
    width, height = 512, 256
    u = (np.arange(width)[None, :] + 0.5) / width
    v = (np.arange(height)[:, None] + 0.5) / height
    latitude, spot_latitude = np.pi * (0.5 - v), np.pi * (0.5 - SPOT_V)
    cos_angle = (np.sin(latitude) * np.sin(spot_latitude)
                 + np.cos(latitude) * np.cos(spot_latitude) * np.cos(2 * np.pi * (u - SPOT_U)))
    sigma = math.radians(1.4)
    spot = 1000 * np.exp((cos_angle - 1) / sigma ** 2)
    gradient = 0.035 + 0.025 * (1 - v) + 0.012 * np.sin(2 * np.pi * u) + 0.008 * np.cos(4 * np.pi * u + 1)
    rgb = gain * (gradient[..., None] * (1.0, 0.9, 0.8) + spot[..., None])
    pfm = path.with_suffix(".pfm")
    pfm.write_bytes(f"PF\n{width} {height}\n-1.0\n".encode() + rgb[::-1].astype("<f4").tobytes())
    subprocess.run([oiiotool, str(pfm), "-d", "float", "-o", str(path)], check=True)


def build_scene(cmds, silica, texture, *, new_scene=True):
    if new_scene:
        cmds.file(new=True, force=True)
    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", True)
    cmds.setAttr(f"{globals_node}.transparentBackground", False)
    camera, camera_shape = cmds.camera(name="DomeTestCamera", focalLength=18)
    for axis in ("horizontal", "vertical"):
        cmds.setAttr(f"{camera_shape}.{axis}FilmAperture", 36 / 25.4)
    cmds.setAttr(f"{camera_shape}.filmFit", 1)
    pitch, yaw = map(math.radians, (CAMERA_PITCH, CAMERA_YAW))
    forward = (-math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch))
    # A 90-degree field of view frames the sky spot and a sphere centered 4.5 units down the lens.
    center = (0, 1.25, 0)
    cmds.setAttr(f"{camera}.translate", *(c - 4.5 * a for c, a in zip(center, forward)), type="double3")
    cmds.setAttr(f"{camera}.rotate", CAMERA_PITCH, CAMERA_YAW, 0, type="double3")
    sphere = cmds.polySphere(name="DiffuseSphere", radius=1.25, subdivisionsAxis=64, subdivisionsHeight=48)[0]
    cmds.move(*center, sphere)
    floor = cmds.polyPlane(name="Floor", width=40, height=40)[0]
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name="DiffuseGrey")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="DiffuseGreySG")
    cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader")
    cmds.setAttr(f"{shader}.baseColor", 0.5, 0.5, 0.5, type=cmds.getAttr(f"{shader}.baseColor", type=True))
    cmds.setAttr(f"{shader}.specularWeight", 0.0)
    cmds.sets([sphere, floor], edit=True, forceElement=group)

    transform = silica.create_hdri_skydome(str(texture))
    dome = cmds.listRelatives(transform, shapes=True, fullPath=True)[0]
    file_node = cmds.listConnections(f"{dome}.color", source=True, destination=False, type="file")[0]
    cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
    cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
    cmds.setAttr(f"{transform}.rotate", *DOME_ROTATION, type="double3")
    cmds.setAttr(f"{dome}.intensity", INTENSITY)
    cmds.setAttr(f"{dome}.exposure", EXPOSURE)
    add_string(cmds, dome, "silicaLightGroup", "sky")
    return camera, camera_shape, transform, dome, file_node



def verify_ipr_watches(cmds, transform, dome, file_node, texture, alternate):
    from silica_render_view import SilicaFrameBuffer

    changed = threading.Event()
    watcher = SimpleNamespace(_ipr_nodes=set(), _ipr_node_callbacks=[],
                              _ipr_input_changed=SimpleNamespace(emit=changed.set))
    watcher._clear_ipr_node_callbacks = lambda: SilicaFrameBuffer._clear_ipr_node_callbacks(watcher)
    try:
        SilicaFrameBuffer._watch_ipr_inputs(watcher)
        for plug, value, original, kwargs in (
            (f"{dome}.intensity", 2.0, INTENSITY, {}),
            (f"{dome}.exposure", 1.0, EXPOSURE, {}),
            (f"{transform}.rotateY", 75.0, DOME_ROTATION[1], {}),
            (f"{file_node}.fileTextureName", str(alternate), str(texture), {"type": "string"}),
        ):
            changed.clear()
            cmds.setAttr(plug, value, **kwargs)
            assert changed.is_set(), f"Frame Buffer's Auto-IPR did not see {plug}"
            cmds.setAttr(plug, original, **kwargs)
    finally:
        watcher._clear_ipr_node_callbacks()
    print("PASS Frame Buffer Auto-IPR observes dome intensity, exposure, rotation and file path edits")


def dome_values(stage, report, texture):
    from pxr import UsdGeom, UsdLux

    assert len(report["lights"]) == 1 and report["light_groups"] == ["sky"], report
    prim = stage.GetPrimAtPath(report["lights"][0]["prim"])
    assert prim.IsA(UsdLux.DomeLight), prim
    inputs = {attr.GetName(): attr.Get() for attr in prim.GetAuthoredAttributes()
              if attr.GetName().startswith("inputs:")}
    assert Path(inputs["inputs:texture:file"].path) == texture, inputs
    assert str(texture) in report["assets"], report["assets"]
    assert inputs["inputs:texture:format"] == "latlong", inputs
    assert (inputs["inputs:intensity"], inputs["inputs:exposure"]) == (INTENSITY, EXPOSURE), inputs
    assert prim.GetAttribute("visibleInPrimaryRay").Get() is True, prim
    return inputs, UsdGeom.Xformable(prim).GetLocalTransformation()


def render_arnold(cmds, camera_shape, root, oiiotool, kick):
    import mtoa.core

    mtoa.core.createOptions()
    arnold_reference.disable_autotx(cmds)
    cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
    cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
    cmds.setAttr("defaultArnoldRenderOptions.GIDiffuseDepth", 0)
    cmds.setAttr("defaultResolution.width", SIZE)
    cmds.setAttr("defaultResolution.height", SIZE)
    cmds.setAttr("defaultResolution.deviceAspectRatio", 1.0)
    cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")
    ass, exr = root / "dome.ass", root / "arnold.exr"
    cmds.arnoldExportAss(f=str(ass), cam=camera_shape, mask=255, asciiAss=True,
                         lightLinks=False, shadowLinks=False)
    ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
    arnold_reference.render_ass(kick, ass, exr, SIZE, SIZE, ARNOLD_AA)
    return metrics(read(oiiotool, exr, "R,G,B"))


def spot_metrics(luma):
    # This rectangle contains sky only and bounds the full spot well above the sphere and floor.
    sky = luma[:int(0.34 * SIZE)]
    peak = float(sky.max())
    assert peak > 20.0, f"HDR spot missing from the sky region (peak {peak:.4g})"
    weights = spot_weights(sky, peak)
    assert not (weights[0].any() or weights[-1].any() or weights[:, 0].any() or weights[:, -1].any()), (
        "HDR spot clipped by the sky measurement region")
    return centroid(weights), float(sky.mean())


def spot_weights(luma, peak):
    return np.maximum(luma - 0.1 * peak, 0)


def centroid(weights):
    y, x = np.indices(weights.shape) + 0.5
    total = weights.sum()
    return [float((weights * axis).sum() / total) for axis in (x, y)]


def metrics(image):
    assert image.shape == (SIZE, SIZE, 3) and np.isfinite(image).all(), image.shape
    luma = image @ (0.2126, 0.7152, 0.0722)
    spot, sky_mean = spot_metrics(luma)
    y, x = np.indices(luma.shape) + 0.5 - SIZE / 2
    # The silhouette's radius is ~27.8 pixels; keep the high-contrast lit side, 2 px inside the edge.
    sphere = x * x + y * y <= 26 ** 2
    weights = luma[sphere]
    dx, dy = float(weights @ x[sphere]), float(weights @ -y[sphere])
    assert weights.mean() > 0 and math.hypot(dx, dy) / weights.sum() > 0.5, "No directional sphere lighting"
    # Directly lit floor left of the sphere's shadow, below the horizon.
    floor = luma[FLOOR_ROWS[0]:FLOOR_ROWS[1], FLOOR_COLS[0]:FLOOR_COLS[1]]
    return {"spot_xy": spot, "sky_mean": sky_mean, "sphere_angle": math.degrees(math.atan2(dy, dx)),
            "sphere_mean": float(weights.mean()), "floor_mean": float(floor.mean())}


def compare(actual, expected):
    offset = math.dist(actual["spot_xy"], expected["spot_xy"])
    angle = abs((actual["sphere_angle"] - expected["sphere_angle"] + 180) % 360 - 180)
    sky = actual["sky_mean"] / expected["sky_mean"]
    sphere = actual["sphere_mean"] / expected["sphere_mean"]
    floor = actual["floor_mean"] / expected["floor_mean"]
    detail = (f"Cycles {actual}, Arnold {expected}, spot offset {offset:.3f} px, "
              f"sky ratio {sky:.4f}, lit-side offset {angle:.3f} deg, sphere ratio {sphere:.4f}, "
              f"floor ratio {floor:.4f}")
    assert (offset <= SPOT_TOL_PX and angle <= ANGLE_TOL_DEG and abs(sky - 1) <= BACKGROUND_REL_TOL
            and abs(sphere - 1) <= SPHERE_REL_TOL and abs(floor - 1) <= FLOOR_REL_TOL), detail
    print(f"PASS Moldavite dome vs Arnold ({detail})")


def render_cycles(root, install, oiiotool, usd, report, texture):
    from cycles_preview import CyclesPreviewSession

    session = CyclesPreviewSession()
    try:
        def render(name):
            out = root / f"{name}.exr"
            command = [str(install.driver), "--quiet", "--input", str(usd), "--camera", report["camera"],
                       "--device", "CPU", "--width", str(SIZE), "--height", str(SIZE), "--samples", str(SPP),
                       "--seed", str(SEED), "--max-bounces", "1", "--diffuse-bounces", "0",
                       "--opaque", "--output", f"beauty={out}"]
            reply = session.render(command, install.env(), threading.Event(), assets=report["assets"])
            assert reply and reply.status == "ok", (name, reply, session.log_tail())
            return reply, metrics(read(oiiotool, out, "R,G,B"))

        first, baseline = render("cycles")
        second, _ = render("cycles_reused")
        assert not first.updated and second.updated, (first, second)
        # Leave the original asset on disk, including when --keep is used to inspect the scene.
        changed_texture = root / "changed.exr"
        write_hdr(oiiotool, changed_texture, gain=0.5)
        texture.rename(root / "original.exr")
        try:
            changed_texture.replace(texture)
            reloaded, shaded = render("cycles_reloaded")
        finally:
            (root / "original.exr").replace(texture)
        ratio = shaded["sky_mean"] / baseline["sky_mean"]
        assert not reloaded.updated and math.isclose(ratio, 0.5, rel_tol=0.05), (reloaded, ratio)
        print(f"PASS kept Cycles driver reloads an HDRI rewritten at the same path (sky ratio {ratio:.4f})")
        return baseline
    finally:
        session.close()


def verify(cmds, silica, root, oiiotool, args):
    refresh = arnold_reference.refresh_requested()
    expected = None
    if not refresh:
        expected = arnold_reference.load(REFERENCE, required_cases=(CASE,))[CASE]
    texture = root / "sky.exr"
    write_hdr(oiiotool, texture)
    camera, camera_shape, transform, dome, file_node = build_scene(cmds, silica, texture)
    import cycles_render

    alternate = root / "alternate.exr"
    alternate.write_bytes(texture.read_bytes())
    verify_ipr_watches(cmds, transform, dome, file_node, texture, alternate)
    usd = root / "silica.usda"
    stage, report = export(cmds, usd, camera, size=SIZE, spp=SPP)
    silica_values = dome_values(stage, report, texture)

    arnold_reference.replace_with_arnold_dome(cmds, dome)
    arnold_stage, arnold_report = export(cmds, root / "arnold.usda", camera, size=SIZE, spp=SPP)
    arnold_values = dome_values(arnold_stage, arnold_report, texture)
    assert silica_values == arnold_values, (silica_values, arnold_values)
    print("PASS Moldavite and Arnold domes author identical Cycles inputs and transforms")

    if refresh:
        expected = render_arnold(cmds, camera_shape, root, oiiotool, args.kick)
        meta = arnold_reference.refresh_metadata(Path(__file__).stem, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, {CASE: expected}, {**meta, "size": SIZE, "arnold_aa": ARNOLD_AA})
        print(f"Stored Arnold reference for {CASE}: {expected}")
    actual = render_cycles(root, cycles_render.require_install(), oiiotool, usd, report, texture)
    compare(actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, help="parent directory for retained fixtures, stages and renders")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])
    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        import silica_maya as silica

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)
        oiiotool = args.oiiotool or silica._find_tool("oiiotool", [str(Path(args.kick).with_name("oiiotool"))])
        if not oiiotool:
            parser.error("set --oiiotool to the OpenImageIO executable")
        with ExitStack() as stack:
            if args.keep:
                args.keep.mkdir(parents=True, exist_ok=True)
                root = Path(mkdtemp(prefix="silica-dome-", dir=args.keep.resolve()))
                print(f"Moldavite dome verification files: {root}")
            else:
                root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-dome-")))
            (root / "workspace.mel").write_text('workspace -fr "sourceImages" "sourceimages";\n')
            cmds.workspace(str(root), openWorkspace=True)
            verify(cmds, silica, root, oiiotool, args)
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
