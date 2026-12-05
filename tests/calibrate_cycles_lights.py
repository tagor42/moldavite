#!/usr/bin/env python3
"""Calibrate Maya light translation for Cycles (hdCycles) against Arnold (MtoA).

Every case is one Maya light over a large white diffuse plane (openPBRSurface, base 0.5, no
specular) seen from above. Maya exports each case three ways:
  arnold.ass    MtoA (arnoldExportAss): the reference, rendered with kick
  cycles.usda   MayaUSD geometry/camera/material without lights + maya_usd_lights.py lights
  mayausd.usda  MayaUSD including its own light export (the old path, for comparison)
Both USD files carry the Cycles material network and render with usdrecord + hdCycles (Metal),
with --disableCameraLight: by default usdrecord adds a headlight that brightens every render.

Mesh light cases light the floor with an emitter mesh carrying an aiMeshLight (MtoA's
createMeshLight). "aiMeshLight" cases keep it: all three renderers get the same Maya scene, and
cycles.usda gets the emitter from cycles_render._author_mesh_lights as a final frame does.
"meshLight" cases swap it for the plugin's silicaMeshLight attributes with the same values after
the Arnold export. MayaUSD exports neither, so the mayausd column shows hdCycles' grey sky for a
scene without lights.

Comparison: images are averaged in 16x16 pixel blocks (removes filter and noise differences);
blocks where Arnold is below 2 % of its brightest block are ignored. Per case:
  ratio      total Cycles / total Arnold over the lit blocks (overall brightness)
  p10, p90   10th and 90th percentile of the per-block ratio (shape: falloff, cone, size)
  channels   per-channel overall ratio (colour)
  spill      share of Cycles' energy in blocks Arnold leaves unlit, minus Arnold's own share
             (light where Arnold has none: too wide a cone, a missing cut-off)
A case passes when |ratio - 1| and every |channel - 1| are <= 3 %, p10/p90 stay within 8 % and
spill <= 1 %.

  mayapy  tests/calibrate_cycles_lights.py --maya-export OUT
  python3 tests/calibrate_cycles_lights.py OUT [--cases a,b] [--skip-render]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SIZE = 192
BLOCK = 16
ARNOLD_AA = 8          # 64 camera samples per pixel
CYCLES_SPP = 256
TOLERANCE = 0.03
SHAPE_TOLERANCE = 0.08
SPILL_TOLERANCE = 0.01
MAYAPY = "/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy"
KICK = "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"
MAYAUSD_USD = "/Applications/Autodesk/mayausd/maya2027/0.38.0_202610071136-3abe23c/mayausd/USD"
HDCYCLES = Path.home() / "silica-build/cycles" / "install-maya" / "hydra"


# name: (maya light type, attribute values on the shape, translate, rotate, scale)
CASES = {
    "distant": ("directionalLight", {"intensity": 1.0}, (0, 0, 0), (-60, 0, 0), (1, 1, 1)),
    "distant_angle10": ("directionalLight", {"intensity": 1.0, "aiAngle": 10.0}, (0, 0, 0), (-90, 0, 0), (1, 1, 1)),
    "point": ("pointLight", {"intensity": 20.0}, (0, 3, 0), (0, 0, 0), (1, 1, 1)),
    "point_radius1": ("pointLight", {"intensity": 20.0, "aiRadius": 1.0}, (0, 3, 0), (0, 0, 0), (1, 1, 1)),
    "point_radius1_nonorm": ("pointLight", {"intensity": 0.5, "aiRadius": 1.0, "aiNormalize": False},
                             (0, 3, 0), (0, 0, 0), (1, 1, 1)),
    "point_scaled": ("pointLight", {"intensity": 20.0, "aiRadius": 0.5}, (0, 3, 0), (0, 0, 0), (2, 2, 2)),
    "point_scaled_nonorm": ("pointLight", {"intensity": 0.5, "aiRadius": 0.5, "aiNormalize": False},
                            (0, 3, 0), (0, 0, 0), (2, 2, 2)),
    "spot": ("spotLight", {"intensity": 50.0, "coneAngle": 50.0, "penumbraAngle": 10.0},
             (0, 4, 0), (-90, 0, 0), (1, 1, 1)),
    "spot_inner_dropoff": ("spotLight", {"intensity": 50.0, "coneAngle": 60.0, "penumbraAngle": -15.0,
                                         "dropoff": 6.0}, (0, 4, 0), (-90, 0, 0), (1, 1, 1)),
    "spot_outer_dropoff": ("spotLight", {"intensity": 50.0, "coneAngle": 40.0, "penumbraAngle": 10.0,
                                         "dropoff": 4.0}, (0, 4, 0), (-90, 0, 0), (1, 1, 1)),
    "spot_radius": ("spotLight", {"intensity": 50.0, "coneAngle": 70.0, "penumbraAngle": 5.0, "aiRadius": 0.5},
                    (0, 4, 0), (-90, 0, 0), (1, 1, 1)),
    "area": ("areaLight", {"intensity": 5.0}, (0, 2, 0), (-90, 0, 0), (1, 1, 1)),
    "area_scaled": ("areaLight", {"intensity": 5.0}, (0, 2, 0), (-90, 0, 0), (2, 0.5, 1)),
    "area_nonorm": ("areaLight", {"intensity": 0.5, "aiNormalize": False}, (0, 2, 0), (-90, 0, 0), (1, 1, 1)),
    "area_exposure_color": ("areaLight", {"intensity": 1.0, "aiExposure": 2.0, "color": (1.0, 0.5, 0.25)},
                            (0, 2, 0), (-90, 0, 0), (1, 1, 1)),
    "area_temperature": ("areaLight", {"intensity": 5.0, "aiUseColorTemperature": True,
                                       "aiColorTemperature": 3200.0}, (0, 2, 0), (-90, 0, 0), (1, 1, 1)),
    "area_temperature_cool": ("areaLight", {"intensity": 5.0, "aiUseColorTemperature": True,
                                            "aiColorTemperature": 10000.0}, (0, 2, 0), (-90, 0, 0), (1, 1, 1)),
    "aiarea": ("aiAreaLight", {"intensity": 5.0}, (0, 2, 0), (-90, 0, 0), (1.5, 1.5, 1.5)),
    "aiarea_exposure_nonorm": ("aiAreaLight", {"intensity": 0.5, "aiExposure": 1.0, "aiNormalize": False},
                               (0, 2, 0), (-90, 0, 0), (1.5, 1.0, 1.0)),
    "spot_nonuniform": ("spotLight", {"intensity": 50.0, "coneAngle": 40.0, "penumbraAngle": 5.0},
                        (0, 4, 0), (-90, 0, 0), (1, 3, 1)),
    "dome": ("aiSkyDomeLight", {"intensity": 1.0}, (0, 0, 0), (0, 0, 0), (1, 1, 1)),
    "dome_exposure_color": ("aiSkyDomeLight", {"intensity": 0.5, "aiExposure": 1.0, "color": (0.5, 0.7, 1.0)},
                            (0, 0, 0), (0, 0, 0), (1, 1, 1)),
    "dome_texture": ("aiSkyDomeLight", {"intensity": 1.0, "color": (0.3, 0.3, 0.3)},
                     (0, 0, 0), (0, 25, 0), (1, 1, 1)),
    # Mesh lights: an emitter mesh (OPTIONS "emitter", default a 2x2 plane) over the floor. The
    # Arnold reference is an aiMeshLight on it (mtoa.utils.createMeshLight) with these values; the
    # plugin's silicaMeshLight attributes then replace it, with the same values. The plane is
    # turned over (rotate 180) to face the floor.
    "mesh": ("meshLight", {"intensity": 5.0}, (0, 2, 0), (180, 0, 0), (1, 1, 1)),
    "mesh_scaled": ("meshLight", {"intensity": 5.0}, (0, 2, 0), (180, 0, 0), (2, 1, 1.5)),
    "mesh_nonorm": ("meshLight", {"intensity": 0.5, "aiNormalize": False}, (0, 2, 0), (180, 0, 0), (1, 1, 1)),
    "mesh_exposure_color": ("meshLight", {"intensity": 1.0, "aiExposure": 2.0, "color": (1.0, 0.5, 0.25)},
                            (0, 2, 0), (180, 0, 0), (1, 1, 1)),
    "mesh_one_sided": ("meshLight", {"intensity": 10.0}, (0, 2, 0), (0, 0, 0), (1, 1, 1)),
    "mesh_sphere": ("meshLight", {"intensity": 20.0}, (0, 3, 0), (0, 0, 0), (1, 1, 1)),
    # MtoA's aiMeshLight node itself, rendered by the plugin in Cycles. showOriginalMesh:
    # the source mesh renders as well, with its own material, where the light is. lightVisible: the
    # camera sees the emitter (turned up to face it) with the light's radiance.
    "aimesh": ("aiMeshLight", {"intensity": 5.0}, (0, 2, 0), (180, 0, 0), (1, 1, 1)),
    "aimesh_nonorm_temperature": ("aiMeshLight", {"intensity": 0.5, "aiNormalize": False, "aiExposure": 1.0,
                                                  "aiUseColorTemperature": True, "aiColorTemperature": 3200.0},
                                  (0, 2, 0), (180, 0, 0), (1.5, 1, 1)),
    "aimesh_light_transform": ("aiMeshLight", {"intensity": 5.0, "color": (0.5, 0.8, 1.0)},
                               (0, 2, 0), (180, 0, 0), (1, 1, 1)),
    "aimesh_sphere": ("aiMeshLight", {"intensity": 20.0}, (0, 3, 0), (0, 0, 0), (1, 1, 1)),
    "aimesh_shown": ("aiMeshLight", {"intensity": 5.0, "showOriginalMesh": True}, (0, 2, 0), (180, 0, 0), (1, 1, 1)),
    "aimesh_visible": ("aiMeshLight", {"intensity": 5.0, "lightVisible": True}, (0, 2, 0), (0, 0, 0), (1, 1, 1)),
    # A visible light seen from behind as well (two planes: the left faces the floor, the right the camera).
    "aimesh_visible_back": ("aiMeshLight", {"intensity": 10.0, "lightVisible": True}, (0, 2, 0), (0, 0, 0), (1, 1, 1)),
}

# Differences that come from a renderer's light model and are documented rather than fixed.
# Only the listed metrics are relaxed; overall brightness and colour must still pass.
KNOWN = {}
_BLACK_BACK = ("Arnold renders a visible mesh light (lightVisible) as real geometry: its back faces are an "
               "opaque black surface. Cycles shows what is behind them (here the lit floor, where "
               "Arnold is black); the light itself matches", ("spill",))
KNOWN.update({("cycles", "aimesh_visible_back"): _BLACK_BACK})

# Extra setup per case: a camera looking at the horizon, a generated lat-long texture on the light
# colour (asymmetric in azimuth and elevation, so rotation or mirroring errors change the colours;
# the colour attribute is set too, to check that the texture replaces it) and a visible dome.
OPTIONS = {
    "dome_texture": {"camera": ((0, 1, 0), (0, 60, 0)), "texture": "gradient.hdr", "dome_visible": True},
    # One mesh, two 2x2 planes: the left one faces the floor, the right one faces away. Arnold's
    # mesh light emits from the front only, so only the left half of the floor is lit.
    "mesh_one_sided": {"emitter": ("two_planes", 2.0, 2.0)},
    "mesh_sphere": {"emitter": ("sphere", 0.5)},
    "aimesh_sphere": {"emitter": ("sphere", 0.5)},
    # The light transform under the mesh moved and scaled on its own: Arnold places the emitter
    # with the light's world matrix, not the mesh's.
    "aimesh_light_transform": {"light_transform": ((1.5, 0, 0.5), (1.5, 1, 0.75))},
    # 12/7 units are 32 pixels at the plane's distance: the edges of the visible emitter and of the
    # shown mesh fall on block boundaries (a partly covered pixel depends on the pixel filter).
    "aimesh_shown": {"emitter": ("plane", 12 / 7, 12 / 7)},
    "aimesh_visible": {"emitter": ("plane", 12 / 7, 12 / 7)},
    "aimesh_visible_back": {"emitter": ("two_planes", 12 / 7, 12 / 7)},
}


# ---------------------------------------------------------------------------
# Stage 1: Maya export (mayapy)
# ---------------------------------------------------------------------------

def write_gradient_hdr(path: Path, width: int = 256, height: int = 128) -> None:
    """Radiance .hdr lat-long: R rises with u, G falls with u squared, B falls from zenith."""
    import math as _m

    rows = []
    for y in range(height):
        v = (y + 0.5) / height
        row = bytearray()
        for x in range(width):
            u = (x + 0.5) / width
            rgb = (0.1 + 0.9 * u, 0.1 + 0.9 * (1 - u) ** 2, 0.1 + 0.9 * (1 - v))
            peak = max(rgb)
            mantissa, exponent = _m.frexp(peak)
            scale = mantissa * 256.0 / peak
            row += bytes([int(c * scale) for c in rgb] + [exponent + 128])
        rows.append(bytes(row))
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode()
    path.write_bytes(header + b"".join(rows))


def _build_case(cmds, kind, values, translate, rotate, scale, options=None, out=None):
    cmds.file(new=True, force=True)
    plane = cmds.polyPlane(name="Ground", width=20, height=20, subdivisionsX=1, subdivisionsY=1)[0]
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name="White")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="WhiteSG")
    cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader")
    cmds.sets(plane, edit=True, forceElement=group)
    cmds.setAttr(f"{shader}.baseColor", 0.5, 0.5, 0.5, type="double3")
    cmds.setAttr(f"{shader}.specularWeight", 0.0)

    cam, cam_shape = cmds.camera(name="CalibCam", focalLength=35.0)
    cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", 36 / 25.4)
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", 36 / 25.4)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    options = options or {}
    cam_translate, cam_rotate = options.get("camera", ((0, 12, 0), (-90, 0, 0)))
    cmds.move(*cam_translate, cam)
    cmds.rotate(*cam_rotate, cam)

    if kind in ("meshLight", "aiMeshLight"):
        import mtoa.utils

        emitter = options.get("emitter", ("plane", 2.0, 2.0))
        if emitter[0] == "sphere":
            light = cmds.polySphere(name="CalibLight", radius=emitter[1], subdivisionsAxis=32,
                                    subdivisionsHeight=16)[0]
        elif emitter[0] == "two_planes":
            down, up = (cmds.polyPlane(width=emitter[1], height=emitter[2], subdivisionsX=1, subdivisionsY=1)[0]
                        for _ in range(2))
            cmds.rotate(180, 0, 0, down)
            cmds.move(-2.5, 0, 0, down)
            cmds.move(2.5, 0, 0, up)
            light = cmds.polyUnite(down, up, name="CalibLight", constructionHistory=False)[0]
        else:
            light = cmds.polyPlane(name="CalibLight", width=emitter[1], height=emitter[2],
                                   subdivisionsX=1, subdivisionsY=1)[0]
        cmds.select(light)
        mtoa.utils.createMeshLight()
        shape = cmds.ls(type="aiMeshLight", long=True)[0]
        if options.get("light_transform"):
            light_transform = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
            offset, light_scale = options["light_transform"]
            cmds.setAttr(f"{light_transform}.translate", *offset)
            cmds.setAttr(f"{light_transform}.scale", *light_scale)
    else:
        light = cmds.shadingNode(kind, asLight=True, name="CalibLight")
        shape = (cmds.listRelatives(light, shapes=True) or [light])[0]
    for attr, value in values.items():
        if isinstance(value, tuple):
            cmds.setAttr(f"{shape}.{attr}", *value, type="double3")
        else:
            cmds.setAttr(f"{shape}.{attr}", value)
    cmds.move(*translate, light)
    cmds.rotate(*rotate, light)
    cmds.scale(*scale, light)
    if options.get("texture"):
        texture = out / options["texture"]
        write_gradient_hdr(texture)
        file_node = cmds.shadingNode("file", asTexture=True, name="DomeTexture")
        cmds.setAttr(f"{file_node}.fileTextureName", str(texture), type="string")
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
        cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
        cmds.connectAttr(f"{file_node}.outColor", f"{shape}.color", force=True)
    return cam, cam_shape, group


def _to_plugin_mesh_light(cmds, silica, values) -> None:
    """Replace the case's aiMeshLight by the plugin's silicaMeshLight attributes on the mesh, with
    the same values; Arnold's aiMeshLight is hidden from the camera by default (lightVisible)."""
    shape = cmds.listRelatives("CalibLight", shapes=True, type="mesh", fullPath=True)[0]
    cmds.delete(cmds.listRelatives(cmds.ls(type="aiMeshLight", long=True), parent=True, fullPath=True))
    cmds.setAttr(f"{shape}.visibility", True)
    cmds.select("CalibLight")
    silica.make_selected_mesh_light(intensity=values.get("intensity", 1.0), exposure=values.get("aiExposure", 0.0),
                                 color=values.get("color", (1.0, 1.0, 1.0)), normalize=values.get("aiNormalize", True))
    cmds.setAttr("CalibLight.silicaLightVisibleInCamera", False)


def _author_render_settings(usd: Path) -> str:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender

    stage = Usd.Stage.Open(str(usd))
    cams = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    settings = UsdRender.Settings.Define(stage, "/Render/Settings")
    settings.CreateCameraRel().SetTargets([cams[0]])
    settings.CreateResolutionAttr(Gf.Vec2i(SIZE, SIZE))
    settings.GetPrim().CreateAttribute("cycles:samples", Sdf.ValueTypeNames.Int, custom=True).Set(CYCLES_SPP)
    stage.GetRootLayer().Save()
    return cams[0]


def maya_export(out_root: Path, names: list[str]) -> None:
    import maya.standalone

    sys.path[:0] = [str(PROJECT / "maya_scripts"), str(PROJECT / "tests")]
    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)
        import mtoa.core
        import cycles_render
        import maya_usd_lights
        import silica_maya as silica
        from cycles_materials import author_cycles_networks, openpbr_to_principled

        for name in names:
            kind, values, translate, rotate, scale = CASES[name]
            out = out_root / name
            out.mkdir(parents=True, exist_ok=True)
            cam, cam_shape, group = _build_case(cmds, kind, values, translate, rotate, scale,
                                                OPTIONS.get(name), out)
            shader = cmds.listConnections(f"{group}.surfaceShader")[0]

            def get(attr, node=shader):
                value = cmds.getAttr(f"{node}.{attr}")
                return value[0] if isinstance(value, list) else value

            materials = {group: openpbr_to_principled(get)}

            mtoa.core.createOptions()
            ass = out / "arnold.ass"
            cmds.arnoldExportAss(f=str(ass), cam=cam_shape, mask=255, asciiAss=True,
                                 lightLinks=False, shadowLinks=False)
            # The driver points at Maya's denoiser node, which is not exported (as in benchmark_core_engines).
            ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
            if kind == "meshLight":
                _to_plugin_mesh_light(cmds, silica, values)

            export = dict(shadingMode="useRegistry", convertMaterialsTo=["UsdPreviewSurface"],
                          mergeTransformAndShape=True, exportDisplayColor=True)
            cmds.mayaUSDExport(file=str(out / "mayausd.usda"), **export)
            author_cycles_networks(out / "mayausd.usda", materials)
            cam_path = _author_render_settings(out / "mayausd.usda")

            cmds.mayaUSDExport(file=str(out / "cycles.usda"), excludeExportTypes=["Lights"], **export)
            author_cycles_networks(out / "cycles.usda", materials)
            from pxr import Usd

            stage = Usd.Stage.Open(str(out / "cycles.usda"))
            report = maya_usd_lights.author_lights(stage, maya_usd_lights.maya_lights(cmds))
            _, mesh_warnings = cycles_render._author_mesh_lights(cmds, stage)
            report["mesh_light_warnings"] = mesh_warnings
            stage.GetRootLayer().Save()
            _author_render_settings(out / "cycles.usda")
            (out / "case.json").write_text(json.dumps({"kind": kind, "values": values, "camera": cam_path,
                                                       "lights": report}, indent=2, default=str))
            print(f"exported {name}: {report['authored']} skipped={report['skipped']}", flush=True)
    finally:
        maya.standalone.uninitialize()


# ---------------------------------------------------------------------------
# Stage 2: render and compare (python3)
# ---------------------------------------------------------------------------

def read_exr(path: Path):
    """RGB of an EXR as float32 (oiiotool: ffmpeg's EXR decoder clips values above 1)."""
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    from silica_pipeline import find_tool, read_exr_pixels

    tool = find_tool("oiiotool")
    if not tool:
        raise RuntimeError("oiiotool is required to read calibration EXRs.")
    return read_exr_pixels(path, tool)


def block_means(image):
    h, w, c = image.shape
    return image[: h - h % BLOCK, : w - w % BLOCK].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK, c).mean(axis=(1, 3))


def compare(reference, test) -> dict:
    """Brightness, shape and colour of `test` relative to `reference` (pure, unit tested)."""
    import numpy as np

    ref, tst = block_means(reference), block_means(test)
    ref_l, tst_l = ref.mean(axis=2), tst.mean(axis=2)
    lit = ref_l > 0.02 * ref_l.max() if ref_l.max() > 0 else np.zeros_like(ref_l, dtype=bool)
    if not lit.any():
        return {"ratio": None, "p10": None, "p90": None, "channels": None, "spill": None, "lit_blocks": 0}
    ratio = float(tst_l[lit].sum() / ref_l[lit].sum())
    per_block = tst_l[lit] / ref_l[lit]
    channels = [float(tst[..., i][lit].sum() / max(ref[..., i][lit].sum(), 1e-12)) for i in range(3)]
    spill = float(tst_l[~lit].sum() / max(tst_l.sum(), 1e-12) - ref_l[~lit].sum() / max(ref_l.sum(), 1e-12))
    return {"ratio": round(ratio, 4), "p10": round(float(np.percentile(per_block, 10)), 4),
            "p90": round(float(np.percentile(per_block, 90)), 4), "channels": [round(c, 4) for c in channels],
            "spill": round(spill, 4), "lit_blocks": int(lit.sum())}


def passes(result: dict, relax: tuple = ()) -> bool:
    """Pass criteria; ``relax`` names metrics a documented known difference may miss."""
    if result.get("ratio") is None:
        return False
    checks = {
        "ratio": abs(result["ratio"] - 1) <= TOLERANCE,
        "channels": all(abs(c - 1) <= TOLERANCE for c in result["channels"]),
        "p10": abs(result["p10"] - 1) <= SHAPE_TOLERANCE,
        "p90": abs(result["p90"] - 1) <= SHAPE_TOLERANCE,
        "spill": result["spill"] <= SPILL_TOLERANCE,
    }
    return all(ok for name, ok in checks.items() if name not in relax)


def render(out_root: Path, names: list[str]) -> None:
    env = dict(os.environ, PXR_PLUGINPATH_NAME=str(HDCYCLES), PYTHONPATH=f"{MAYAUSD_USD}/lib/python",
               CYCLES_DEVICE="METAL")
    for name in names:
        out = out_root / name
        camera = json.loads((out / "case.json").read_text())["camera"]
        with (out / "kick.log").open("w") as log:
            subprocess.run([KICK, "-dw", "-dp", "-i", str(out / "arnold.ass"), "-o", str(out / "arnold.exr"),
                            "-as", str(ARNOLD_AA), "-r", str(SIZE), str(SIZE), "-v", "2"],
                           stdout=log, stderr=subprocess.STDOUT, check=True, cwd=out)
        dome_flag = ["--enableDomeLightVisibility"] if OPTIONS.get(name, {}).get("dome_visible") else []
        for variant in ("cycles", "mayausd"):
            with (out / f"{variant}.log").open("w") as log:
                subprocess.run([MAYAPY, f"{MAYAUSD_USD}/bin/usdrecord", "--renderer", "Cycles", "--camera", camera,
                                "--imageWidth", str(SIZE), "--renderSettingsPrimPath", "/Render/Settings",
                                "--colorCorrectionMode", "disabled", "--disableCameraLight", *dome_flag,
                                f"{variant}.usda", f"{variant}.exr"],
                               stdout=log, stderr=subprocess.STDOUT, check=True, cwd=out, env=env)
        print(f"rendered {name}", flush=True)


def analyze(out_root: Path, names: list[str]) -> dict:
    report = {"settings": {"size": SIZE, "block": BLOCK, "arnold_aa": ARNOLD_AA, "cycles_spp": CYCLES_SPP,
                           "tolerance": TOLERANCE, "shape_tolerance": SHAPE_TOLERANCE,
                           "spill_tolerance": SPILL_TOLERANCE}, "cases": {}}
    for name in names:
        out = out_root / name
        arnold = read_exr(out / "arnold.exr")
        entry = {"maya": CASES[name][0], "values": CASES[name][1]}
        for variant in ("cycles", "mayausd"):
            if not (out / f"{variant}.exr").exists():
                continue
            result = compare(arnold, read_exr(out / f"{variant}.exr"))
            result["pass"] = passes(result)
            entry[variant] = result
        report["cases"][name] = entry
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--maya-export", action="store_true", help="stage 1, run under mayapy")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args(argv)
    names = [n for n in args.cases.split(",") if n]
    unknown = [n for n in names if n not in CASES]
    if unknown:
        parser.error(f"unknown cases: {unknown}")
    out = args.out.resolve()
    if args.maya_export:
        maya_export(out, names)
        return 0
    if not args.skip_render:
        subprocess.run([MAYAPY, __file__, str(out), "--maya-export", "--cases", ",".join(names)], check=True)
        render(out, names)
    report = analyze(out, names)
    (out / "calibration.json").write_text(json.dumps(report, indent=2))
    failed = []

    def state(engine: str, name: str, result: dict) -> str:
        known = KNOWN.get((engine, name))
        if result["pass"]:
            return "PASS"
        if known and passes(result, relax=known[1]):
            result["known_difference"] = known[0]
            return "KNOWN"
        failed.append(f"{engine}:{name}")
        return "FAIL"

    for name, entry in report["cases"].items():
        c, m = entry["cycles"], entry["mayausd"]
        print(f"{name:22s} cycles ratio={c['ratio']} p10={c['p10']} p90={c['p90']} spill={c['spill']} "
              f"rgb={c['channels']} {state('cycles', name, c)} | mayausd ratio={m['ratio']}")
    (out / "calibration.json").write_text(json.dumps(report, indent=2))
    if failed:
        print("failed:", ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
