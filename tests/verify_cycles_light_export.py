"""MayaUSD light, retained-driver, and licensed Arnold reference checks. Run with mayapy."""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
# The suite runs each test through runpy.run_path, which does not put the test's folder on sys.path.
sys.path.insert(0, str(PROJECT / "tests"))

SIZE = 192
SPP = 256
ARNOLD_AA = 8
REFERENCE = "cycles_light_export"
PHOTO_ORIGIN = (0, 3, -0.5)
PHOTO_CAMERA = (0, 7, 12)
PHOTO_CAMERA_TILT = -25
PHOTO_CAMERA_WIDTH = 12
RECEIVER_REL_TOL = 0.08
LOBE_LIMIT_DEG = 3.0
AREA_CASES = ("area_quad", "area_disk")
IES_CASES = ("ies_point", "ies_finite")
CASES = (*AREA_CASES, *IES_CASES, "area_quad_receiver", "area_disk_receiver")
NATIVE_PASS = "PASS native light export without MtoA"


def light(cmds, kind, name, **values):
    node = cmds.shadingNode(kind, asLight=True, name=name)
    shape = (cmds.listRelatives(node, shapes=True, fullPath=True) or cmds.ls(node, long=True))[0]
    for attr, value in values.items():
        set_attr(cmds, shape, attr, value)
    return shape.rsplit("|", 1)[0], shape


def set_attr(cmds, node, attr, value):
    plug = f"{node}.{attr}"
    if isinstance(value, str):
        cmds.setAttr(plug, value, type="string")
    elif isinstance(value, tuple):
        cmds.setAttr(plug, *value, type=cmds.getAttr(plug, type=True))
    else:
        cmds.setAttr(plug, value)


def add_string(cmds, node, name, value):
    cmds.addAttr(node, longName=name, dataType="string")
    set_attr(cmds, node, name, value)


def scene(cmds, silica, *, offscreen_mesh=True):
    cmds.file(new=True, force=True)
    globals_node = silica.ensure_globals_node()
    cam, shape = cmds.camera(name="LightTestCam", focalLength=35)
    cmds.setAttr(f"{shape}.horizontalFilmAperture", 36 / 25.4)
    cmds.setAttr(f"{shape}.verticalFilmAperture", 36 / 25.4)
    cmds.setAttr(f"{shape}.filmFit", 1)  # horizontal
    if offscreen_mesh:
        cmds.move(100, 0, 0, cmds.polyPlane(name="Offscreen")[0])
    return cam, shape, globals_node


def export(cmds, out, camera, *, size=SIZE, spp=SPP):
    import cycles_render
    from pxr import Usd

    report = cycles_render.export_stage(cmds, out, camera=camera, width=size, height=size, spp=spp)
    stage = Usd.Stage.Open(str(out))
    assert stage, out
    return stage, report


def camera_attrs(stage, report):
    from pxr import Sdf

    values = {}
    for record in report["lights"]:
        prim = stage.GetPrimAtPath(record["prim"])
        attr = prim.GetAttribute("visibleInPrimaryRay")
        assert attr.IsCustom() and attr.GetTypeName() == Sdf.ValueTypeNames.Bool, prim
        assert attr.HasAuthoredValueOpinion(), prim
        assert not prim.HasAttribute("inputs:visibleInPrimaryRay"), prim
        values[record["shape"]] = attr.Get()
    return values


def mtoa_loaded(cmds):
    try:
        return bool(cmds.pluginInfo("mtoa", q=True, loaded=True))
    except RuntimeError:  # MtoA may not be registered in this process.
        return False


def verify_native_export(cmds, silica, root):
    from pxr import UsdLux

    cam, _, globals_node = scene(cmds, silica)
    _, area = light(cmds, "areaLight", "NativeArea")
    _, point = light(cmds, "pointLight", "NativePoint", lightRadius=0.5)
    assert not mtoa_loaded(cmds) and all(not cmds.attributeQuery("aiCamera", node=shape, exists=True)
                                         for shape in (area, point))

    camera_flags, authored = {}, {}
    for name, enabled in (("on", True), ("off", False)):
        cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", enabled)
        stage, report = export(cmds, root / f"{name}.usda", cam, size=4, spp=1)
        assert not mtoa_loaded(cmds)
        camera_flags[name] = camera_attrs(stage, report)
        assert camera_flags[name] == {area: False, point: False}, report
        prims = {record["shape"]: stage.GetPrimAtPath(record["prim"]) for record in report["lights"]}
        assert prims[area].IsA(UsdLux.RectLight) and prims[point].IsA(UsdLux.SphereLight), prims
        assert prims[point].GetAttribute("inputs:radius").Get() == 0.5, prims[point]
        authored[name] = {shape: {attr.GetName(): attr.Get() for attr in prim.GetAuthoredAttributes()}
                          for shape, prim in prims.items()}
    assert authored["on"] == authored["off"], authored
    print(f"{NATIVE_PASS} (lightsVisibleInCamera on/off, visibleInPrimaryRay {camera_flags})")


def write_ies(path):
    """Type C with a broad off-axis lobe and unequal C-planes, including a duplicated C360."""
    vertical = list(range(0, 181, 15))
    horizontal = list(range(0, 361, 30))
    lines = ["IESNA:LM-63-2002", "[TEST] Moldavite asymmetric fixture", "TILT=NONE",
             f"1 1000 1 {len(vertical)} {len(horizontal)} 1 2 0 0 0 1 1 8",
             " ".join(map(str, vertical)), " ".join(map(str, horizontal))]
    for h in horizontal:
        # The maxima sit at vertical 45 degrees, with a broad lobe around horizontal 60.
        azimuth = (1 + math.cos(math.radians(h - 60))) / 2
        candela = (5 if v in (0, 180) else 5 + 240 * azimuth**3 * math.exp(-((v - 45) / 28)**2)
                   for v in vertical)
        lines.append(" ".join(f"{value:.5f}" for value in candela))
    path.write_text("\n".join(lines) + "\n")


def verify_export(cmds, silica, root):
    import mtoa.utils
    from pxr import Sdf, UsdLux, UsdShade

    cam, _, globals_node = scene(cmds, silica)
    _, native = light(cmds, "areaLight", "Native")
    _, quad = light(cmds, "aiAreaLight", "Quad", aiCamera=1)
    _, disk = light(cmds, "aiAreaLight", "Disk", aiTranslator="disk", aiCamera=0.4)
    _, point = light(cmds, "pointLight", "Point", aiRadius=0.5, aiCamera=1)
    _, dome = light(cmds, "aiSkyDomeLight", "Sky", camera=0.6)
    mesh = cmds.polyPlane(name="SilicaEmitter")[0]
    cmds.select(mesh)
    silica.make_selected_mesh_light()
    cmds.setAttr(f"{mesh}.silicaLightVisibleInCamera", True)
    cmds.select(cmds.polyPlane(name="ArnoldEmitter")[0])
    mtoa.utils.createMeshLight()
    arnold_mesh = cmds.ls(type="aiMeshLight", long=True)[0]
    cmds.setAttr(f"{arnold_mesh}.lightVisible", True)

    for name, enabled, mesh_intent in (("on", True, True), ("off", False, True), ("mesh_off", True, False)):
        cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", enabled)
        cmds.setAttr(f"{arnold_mesh}.lightVisible", mesh_intent)
        cmds.setAttr(f"{mesh}.silicaLightVisibleInCamera", mesh_intent)
        stage, report = export(cmds, root / f"{name}.usda", cam)
        assert camera_attrs(stage, report) == {native: False, quad: enabled, disk: enabled,
                                               point: enabled, dome: enabled}, report
        assert {entry["shape"]: entry["type"] for entry in report["lights"]} == {
            native: "RectLight", quad: "RectLight", disk: "DiskLight", point: "SphereLight", dome: "DomeLight"}, report
        for shape, plug in ((disk, "aiCamera"), (dome, "camera")):
            assert any(f"{plug}=" in w and "fractional" in w for w in report["warnings"][f"light {shape}"]), report
        materials = [p for p in stage.Traverse()
                     if str(p.GetPath()).startswith("/SilicaMeshLights/") and p.IsA(UsdShade.Material)]
        assert len(materials) == 2, materials
        assert all(bool(p.GetChild("SkipCamera")) == (not (enabled and mesh_intent)) for p in materials), materials

    cam, _, _ = scene(cmds, silica)
    _, control = light(cmds, "aiAreaLight", "Control")
    _, clean = export(cmds, root / "clean.usda", cam)
    assert not any(k.startswith("light ") for k in clean["warnings"]) and not clean["skipped_lights"], clean
    _, ambient = light(cmds, "ambientLight", "Ambient")
    _, legacy = light(cmds, "ambientLight", "LegacyHDRI")
    add_string(cmds, legacy, "silicaHdriTexture", "/unused/sky.exr")
    hidden, hidden_shape = light(cmds, "ambientLight", "HiddenAmbient")
    cmds.setAttr(f"{hidden}.visibility", False)
    _, volume = light(cmds, "volumeLight", "Volume")
    _, portal = light(cmds, "aiLightPortal", "Portal")
    _, cylinder = light(cmds, "aiAreaLight", "Cylinder", aiTranslator="cylinder")
    add_string(cmds, cylinder, "silicaLightGroup", "omitted")
    _, old_shape = light(cmds, "areaLight", "OldDisk")
    add_string(cmds, old_shape, "silicaLightShape", "disk")
    light(cmds, "aiSkyDomeLight", "DomeA")
    _, extra_dome = light(cmds, "aiSkyDomeLight", "DomeB")
    blocker = cmds.shadingNode("aiLightBlocker", asUtility=True, name="NamedBlocker")
    cmds.connectAttr(f"{blocker}.message", f"{control}.aiFilters[0]", force=True)
    for attr, value in (("aiShadowDensity", 0.4), ("aiShadowColor", (0.1, 0, 0)),
                        ("aiIndirect", 0.4), ("aiSss", 0.4), ("aiVolume", 0.4)):
        set_attr(cmds, control, attr, value)

    project = root / "project"
    profiles = project / "photometry"
    profiles.mkdir(parents=True, exist_ok=True)
    (project / "workspace.mel").write_text('workspace -fr "IES" "photometry";\n')
    cmds.workspace(str(project), openWorkspace=True)
    profile = profiles / "lobe.ies"
    write_ies(profile)
    _, photo = light(cmds, "aiPhotometricLight", "Photometric", aiFilename=profile.name, aiRadius=0.2)
    _, photo_bad = light(cmds, "aiPhotometricLight", "PhotoBad", aiFilename="missing.ies")
    _, spot = light(cmds, "spotLight", "ProfileSpot", coneAngle=50.0)
    add_string(cmds, spot, "silicaIesProfile", "photometry/lobe.ies")
    _, broken = light(cmds, "pointLight", "BrokenSilica")
    add_string(cmds, broken, "silicaIesProfile", "photometry/malformed.ies")
    (profiles / "malformed.ies").write_text("no photometry")

    stage, report = export(cmds, root / "warnings.usda", cam)
    checks = {ambient: ("Arnold", "ambient"), legacy: ("silicaHdriTexture", "sky.exr"),
              volume: ("Arnold", "volume"), portal: ("aiLightPortal", "sampling"),
              cylinder: ("cylinder",), old_shape: ("silicaLightShape", "rect"), extra_dome: ("extra active dome",),
              control: ("aiFilters", "NamedBlocker", "aiShadowDensity", "aiShadowColor", "aiIndirect", "aiSss", "aiVolume"),
              photo_bad: ("aiFilename", "missing.ies"), broken: ("silicaIesProfile", "malformed.ies", "without")}
    for shape, breadcrumbs in checks.items():
        warning = "\n".join(report["warnings"].get(f"light {shape}", []))
        assert all(s in warning for s in breadcrumbs), (shape, breadcrumbs, report["warnings"])
    skipped = {r["shape"]: r["reason"] for r in report["skipped_lights"]}
    assert {ambient, legacy, volume, portal, cylinder, extra_dome, photo_bad, hidden_shape} <= skipped.keys(), skipped
    assert skipped[hidden_shape] == "hidden" and f"light {hidden_shape}" not in report["warnings"], report
    assert "omitted" not in report["light_groups"], report
    prims = {item["shape"]: stage.GetPrimAtPath(item["prim"]) for item in report["lights"]}
    for shape in (photo, spot):
        prim = prims[shape]
        assert prim.IsA(UsdLux.SphereLight) and prim.HasAPI(UsdLux.ShapingAPI), prim
        attr = prim.GetAttribute("inputs:shaping:ies:file")
        assert attr.GetTypeName() == Sdf.ValueTypeNames.Asset and Path(attr.Get().path).samefile(profile), attr
    assert prims[photo].GetAttribute("inputs:radius").Get() > 0.19
    assert prims[spot].GetAttribute("inputs:shaping:cone:angle").Get() == 25.0
    assert not prims[broken].HasAPI(UsdLux.ShapingAPI)
    assert any(Path(p).samefile(profile) for p in report["assets"] if Path(p).is_file()), report["assets"]
    print("PASS stage light flags, IES assets, and named warnings")


def command(install, usd, report, out, device, transparent=False):
    return [str(install.driver), "--quiet", "--input", str(usd), "--camera", report["camera"],
            "--device", device, "--width", str(SIZE), "--height", str(SIZE), "--samples", str(SPP),
            "--max-bounces", "1", "--transparent" if transparent else "--opaque", "--output", f"beauty={out}"]


def verify_serve(cmds, silica, root, install, device, oiiotool):
    from cycles_preview import CyclesPreviewSession
    from verify_cycles_final_frame import read

    for kind, plug in (("aiAreaLight", "aiCamera"), ("aiSkyDomeLight", "camera")):
        cam, _, _ = scene(cmds, silica)
        _, emitter = light(cmds, kind, "Emitter", intensity=2)
        cmds.move(0, 0, -6, cam)
        cmds.rotate(0, 180, 0, cam)  # look into a quad's -Z emitting face
        session = CyclesPreviewSession()
        try:
            requests = [(0, False), (1, False), (0, False)]
            if kind == "aiSkyDomeLight":
                requests += [(None, False), (0, True), (1, True)]
            else:
                requests += [(1, False), (None, False)]
            for i, (value, transparent) in enumerate(requests):
                if value is not None:
                    cmds.setAttr(f"{emitter}.{plug}", value)
                usd = root / f"{kind}_{i}.usda"
                stage, report = export(cmds, usd, cam)
                prim = stage.GetPrimAtPath(report["lights"][0]["prim"])
                if value is None:
                    assert prim.RemoveProperty("visibleInPrimaryRay")
                    stage.GetRootLayer().Save()
                else:
                    assert camera_attrs(stage, report) == {emitter: bool(value)}, report
                out = usd.with_suffix(".exr")
                reply = session.render(command(install, usd, report, out, device, transparent),
                                       install.env(), threading.Event(), assets=report["assets"])
                assert reply and reply.status == "ok" and reply.updated == (i > 0), (
                    kind, i, reply, session.log_tail())
                color = read(oiiotool, out, "R,G,B")[SIZE // 2, SIZE // 2]
                alpha = read(oiiotool, out, "A")[SIZE // 2, SIZE // 2]
                visible = not transparent and (value == 1 or (value is None and kind == "aiSkyDomeLight"))
                assert (color.min() > 0.05 if visible else abs(color).max() < 1e-6), (kind, i, color, reply)
                assert abs(alpha - (0.0 if transparent else 1.0)) < 1e-5, (kind, i, alpha)
        finally:
            session.close()
    print("PASS kept scene follows off/on/off, removed overrides and independent dome alpha")


def surface_metrics(image, *, area=False, lobe=True):
    import numpy as np

    if area:
        center = SIZE // 2
        rgb = np.median(image[center - 8:center + 8, center - 8:center + 8], axis=(0, 1))
        assert rgb.min() > 1e-5, rgb
        mask = image.mean(axis=2) > rgb.mean() * 0.2
        spans = [[row, int(cols[0]), int(cols[-1])] for row, band in enumerate(mask)
                 if (cols := np.flatnonzero(band)).size]
        assert 5 < len(spans) < SIZE - 5, spans
        return {"interior_rgb": rgb.tolist(), "silhouette": spans}

    theta = math.radians(PHOTO_CAMERA_TILT)
    up = np.array((0, math.cos(theta), math.sin(theta)))
    surfaces = {}
    for name in ("wall", "floor"):
        # Use world coordinates on both receivers so the measurements avoid their shared edge.
        second = np.linspace(0.8, 4.8, 7) if name == "wall" else np.linspace(-4.3, 3.5, 7)
        points = np.array([(x, s, -5) if name == "wall" else (x, 0, s)
                           for s in second for x in np.linspace(-3.6, 3.6, 9)])
        cols = np.rint((0.5 + points[:, 0] / PHOTO_CAMERA_WIDTH) * SIZE - 0.5).astype(int)
        rows = np.rint((0.5 - ((points - PHOTO_CAMERA) @ up) / PHOTO_CAMERA_WIDTH) * SIZE - 0.5).astype(int)
        rgb = np.array([np.median(image[y - 2:y + 3, x - 2:x + 3], axis=(0, 1)) for y, x in zip(rows, cols)])
        luma = rgb.mean(axis=1)
        metrics = surfaces[name] = {"mean_linear_rgb": float(luma.mean())}
        if lobe:
            weights = np.maximum(luma - np.percentile(luma, 20), 0)
            assert weights.sum() > 1e-5, (name, luma)
            direction = np.average(points, axis=0, weights=weights) - PHOTO_ORIGIN
            metrics["lobe_direction"] = (direction / np.linalg.norm(direction)).tolist()
    return surfaces


def compare_metrics(case, actual, expected, *, area=False, lobe=True):
    import numpy as np

    if area:
        def mask(spans):
            result = np.zeros((SIZE, SIZE), dtype=bool)
            for y, left, right in spans:
                result[y, left:right + 1] = True
            return result

        a, b = mask(actual["silhouette"]), mask(expected["silhouette"])
        overlap = np.count_nonzero(a & b) / np.count_nonzero(a | b)
        assert overlap >= 0.95, (case, "silhouette IoU", overlap)
        np.testing.assert_allclose(actual["interior_rgb"], expected["interior_rgb"], rtol=0.08, atol=1e-5,
                                   err_msg=f"{case} interior linear RGB")
        return []
    failures = []
    notes = []
    for surface in ("wall", "floor"):
        a, b = actual[surface], expected[surface]
        reference = b["mean_linear_rgb"]
        assert math.isfinite(reference) and reference > 0, (case, surface, "invalid receiver reference", reference)
        ratio = a["mean_linear_rgb"] / reference
        notes.append(f"{surface} brightness {ratio:.4g}")
        if not 1.0 - RECEIVER_REL_TOL <= ratio <= 1.0 + RECEIVER_REL_TOL:
            failures.append(f"{surface} receiver brightness Cycles/Arnold = {ratio:.4g} "
                            f"({a['mean_linear_rgb']:.6g} / {reference:.6g}, tolerance ±{RECEIVER_REL_TOL:.0%})")
        if lobe:
            cosine = np.dot(a["lobe_direction"], b["lobe_direction"])
            angle = math.degrees(math.acos(float(np.clip(cosine, -1, 1))))
            notes.append(f"{surface} lobe {angle:.2f}°")
            if angle > LOBE_LIMIT_DEG:
                failures.append(f"{surface} lobe error = {angle:.2f}° (limit {LOBE_LIMIT_DEG:.0f}°)")
    assert not failures, "; ".join(failures)
    return notes


def arnold_scene(cmds, silica, case, profile):
    silhouette = case in AREA_CASES
    cam, cam_shape, globals_node = scene(cmds, silica, offscreen_mesh=silhouette)
    if case.startswith("area_"):
        disk = case.startswith("area_disk")
        transform, _ = light(cmds, "aiAreaLight", "VisibleEmitter", aiTranslator="disk" if disk else "quad",
                             intensity=2, aiCamera=int(silhouette), aiNormalize=not disk, aiExposure=1 if disk else 0)
        cmds.scale(1.25, 0.85, 1, transform)
        cmds.rotate(12 if silhouette else -35, 22, 11, transform)
        if silhouette:
            cmds.move(0, 0, -6, cam)
            cmds.rotate(0, 180, 0, cam)
            return cam, cam_shape
    else:
        finite = case == "ies_finite"
        transform, _ = light(cmds, "aiPhotometricLight", "Photometric", aiFilename=str(profile),
                             aiRadius=0.25 if finite else 0.0, intensity=1.0, aiNormalize=True)
        cmds.rotate(-42, 24 if finite else -15, 67 if finite else 38, transform)
    cmds.move(*PHOTO_ORIGIN, transform)
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    cmds.setAttr(f"{cam_shape}.orthographic", True)
    cmds.setAttr(f"{cam_shape}.orthographicWidth", PHOTO_CAMERA_WIDTH)
    cmds.move(*PHOTO_CAMERA, cam)
    cmds.rotate(PHOTO_CAMERA_TILT, 0, 0, cam)
    floor = cmds.polyPlane(name="Floor", width=14, height=14)[0]
    cmds.move(0, 0, 2, floor)
    wall = cmds.polyPlane(name="Wall", width=14, height=7, axis=(0, 0, 1))[0]
    cmds.move(0, 3.5, -5, wall)
    material = cmds.shadingNode("openPBRSurface", asShader=True, name="DiffuseReceiver")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="ReceiverSG")
    cmds.connectAttr(f"{material}.outColor", f"{group}.surfaceShader")
    cmds.sets([wall, floor], edit=True, forceElement=group)
    cmds.setAttr(f"{material}.baseColor", 0.5, 0.5, 0.5, type="double3")
    cmds.setAttr(f"{material}.specularWeight", 0.0)
    return cam, cam_shape


def verify_arnold(cmds, silica, root, install, device, oiiotool, kick):
    import arnold_reference
    import mtoa.core
    from verify_cycles_final_frame import read

    refresh = arnold_reference.refresh_requested()
    script = Path(__file__).stem
    reference = {} if refresh else arnold_reference.load(
        REFERENCE, required_cases=CASES, refresh_script=script)
    profile = root / "asymmetric.ies"
    write_ies(profile)
    stages = {}
    for case in CASES:
        cam, cam_shape = arnold_scene(cmds, silica, case, profile)
        if refresh:
            mtoa.core.createOptions()
            # A licence failure must fail the refresh, not render a watermark into the reference.
            cmds.setAttr("defaultArnoldRenderOptions.abortOnLicenseFail", True)
            # Arnold culls light below its low-light threshold (0.001 by default), which cut a hard
            # edge into the dim IES lobes. That is a sampling shortcut, not the light: the reference
            # renders without it, and Cycles does not copy it.
            cmds.setAttr("defaultArnoldRenderOptions.lowLightThreshold", 0.0)
            cmds.setAttr("defaultResolution.width", SIZE)
            cmds.setAttr("defaultResolution.height", SIZE)
            cmds.setAttr("defaultResolution.deviceAspectRatio", 1)
            cmds.setAttr("defaultArnoldDriver.aiTranslator", "exr", type="string")
            ass, exr = root / f"{case}.ass", root / f"{case}.arnold.exr"
            cmds.arnoldExportAss(f=str(ass), cam=cam_shape, mask=255, asciiAss=True,
                                 lightLinks=False, shadowLinks=False)
            ass.write_text(re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text()))
            arnold_reference.run_kick(
                [kick, "-dw", "-dp", "-i", str(ass), "-o", str(exr), "-as", str(ARNOLD_AA),
                 "-r", str(SIZE), str(SIZE), "-v", "2"], root / f"{case}.kick.log", root)
            reference[case] = surface_metrics(read(oiiotool, exr, "R,G,B"),
                                              area=case in AREA_CASES, lobe=case in IES_CASES)
        usd, exr = root / f"{case}.usda", root / f"{case}.cycles.exr"
        _, report = export(cmds, usd, cam)
        stages[case] = (usd, exr, report)
    if refresh:
        from datetime import date

        meta = arnold_reference.refresh_metadata(script, kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, reference, {**meta, "size": SIZE, "arnold_aa": ARNOLD_AA, "fixture_version": 2})
    failures = []
    for case, (usd, exr, report) in stages.items():
        with (root / f"{case}.cycles.log").open("w") as log:
            subprocess.run(command(install, usd, report, exr, device), env=install.env(), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        area, lobe = case in AREA_CASES, case in IES_CASES
        try:
            metrics = surface_metrics(read(oiiotool, exr, "R,G,B"), area=area, lobe=lobe)
            notes = compare_metrics(case, metrics, reference[case], area=area, lobe=lobe)
        except AssertionError as exc:
            failures.append(f"{case}: {exc}")
        else:
            detail = f" ({', '.join(notes)})" if notes else ""
            print(f"PASS {case} vs Arnold{detail}")
    assert not failures, "\n".join(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # With no arguments (the suite, or a plain mayapy run) every check runs in a temporary folder.
    parser.add_argument("check", nargs="?", default="all", choices=("native", "export", "serve", "arnold", "all"))
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--isolated-native", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    # The suite runner leaves its own argument (this script's path) in sys.argv.
    args = parser.parse_args([a for a in sys.argv[1:] if not a.endswith(".py")])
    scratch = None
    if args.out is None:
        scratch = TemporaryDirectory(prefix="silica-light-export-")
        args.out = Path(scratch.name)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for check in ("native", "export", "serve", "arnold"):
        (root / check).mkdir(exist_ok=True)

    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        import cycles_render
        import silica_maya as silica

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        if args.check in ("native", "export", "all"):
            if mtoa_loaded(cmds):
                assert not args.isolated_native, "MtoA loaded in mayapy with fresh preferences"
                with TemporaryDirectory(prefix="maya-prefs-", dir=root / "native") as prefs:
                    child = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "native", str(root), "--isolated-native"],
                        env={**os.environ, "MAYA_APP_DIR": prefs, "MAYA_SKIP_USERSETUP_PY": "1"},
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    )
                print(child.stdout, end="")
                child.check_returncode()
                # mayapy can print an uncaught traceback and exit zero.
                assert NATIVE_PASS in child.stdout, "Native light export check did not pass"
            else:
                verify_native_export(cmds, silica, root / "native")
        if args.check == "native":
            return

        cmds.loadPlugin("mtoa", quiet=True)
        checks = ("export", "serve", "arnold") if args.check == "all" else (args.check,)
        if "export" in checks:
            verify_export(cmds, silica, root / "export")
        if "serve" in checks or "arnold" in checks:
            install = cycles_render.require_install()
            oiiotool = args.oiiotool or silica._find_tool("oiiotool")
            if not oiiotool:
                parser.error("set --oiiotool to the OpenImageIO executable")
            if "serve" in checks:
                verify_serve(cmds, silica, root / "serve", install, args.device, oiiotool)
            if "arnold" in checks:
                verify_arnold(cmds, silica, root / "arnold", install, args.device, oiiotool, args.kick)
    finally:
        maya.standalone.uninitialize()
        if scratch is not None:
            scratch.cleanup()


if __name__ == "__main__":
    main()
