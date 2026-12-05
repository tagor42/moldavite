"""Per-object ray visibility, shadow catcher and holdout in Cycles (mayapy).

The scene: a red Probe cube on a grey Ground, a Mirror that shows the Probe, a thin Glass box in
front of part of the Probe (it casts no shadow: castsShadows off, so the only shadow on the ground
is the Probe's) and a directional light, seen by a camera. The baseline's Cryptomatte defines
the regions where each visibility switch is measured:

- Probe primaryVisibility off: the Probe leaves the camera image, stays in the mirror and keeps
  its shadow;
- Probe castsShadows off, and the Render Settings shadow switch off: the ground in the Probe's
  shadow is lit like the rest of the ground;
- Probe visibleInReflections off: the Probe leaves the mirror, stays in the camera image;
- Probe visibleInRefractions off: the Probe leaves the glass, stays in the camera image;
- Probe holdout (silicaHoldout): black with alpha 0;
- Ground shadow catcher: transparent where lit, with alpha matching the opaque baseline's
  shadow attenuation.

Then the exported stage's primvars and the driver's object counts, the warnings that are gone,
and the driver's serve mode (Auto-IPR): a render stat, a holdout, a shadow catcher and a hidden
catcher switched in place give the per-process image, alpha and object counts.

  mayapy tests/verify_cycles_object_flags.py [--keep DIR]

Skips (exit 0) when the Cycles driver is not built.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

from verify_cycles_final_frame import manifest, read  # noqa: E402

W, H = 240, 136
CYCLES_SPP = 64
RED = (0.8, 0.06, 0.04)


def _openpbr(cmds, name, color, rough=0.6, **attrs):
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{shader}.baseColor", *color, type="double3")
    cmds.setAttr(f"{shader}.specularRoughness", rough)
    for attr, value in attrs.items():
        cmds.setAttr(f"{shader}.{attr}", value)
    return sg


def build_scene(cmds) -> str:
    ground = cmds.polyPlane(name="Ground", width=24, height=24, sx=1, sy=1)[0]
    cmds.sets(ground, edit=True, forceElement=_openpbr(cmds, "GroundMtl", (0.5, 0.5, 0.5), rough=0.9))
    probe = cmds.polyCube(name="Probe", width=1.2, height=1.2, depth=1.2)[0]
    cmds.move(-1.5, 0.6, 0.5, probe)
    cmds.sets(probe, edit=True, forceElement=_openpbr(cmds, "ProbeMtl", RED))
    mirror = cmds.polyPlane(name="Mirror", width=5, height=3, sx=1, sy=1)[0]
    cmds.rotate(90, -28, 0, mirror)  # faces the camera and the Probe
    cmds.move(1.8, 1.6, -2.5, mirror)
    cmds.sets(mirror, edit=True, forceElement=_openpbr(cmds, "MirrorMtl", (0.9, 0.9, 0.9), rough=0.02,
                                                      baseMetalness=1.0))
    glass = cmds.polyCube(name="Glass", width=1.0, height=1.6, depth=0.08)[0]
    cmds.move(-0.9, 0.8, 2.2, glass)
    cmds.sets(glass, edit=True, forceElement=_openpbr(cmds, "GlassMtl", (1.0, 1.0, 1.0), rough=0.0,
                                                     transmissionWeight=1.0))
    cmds.setAttr("GlassShape.castsShadows", False)
    sun = cmds.directionalLight(name="Sun", intensity=2.0)
    sun_tr = cmds.listRelatives(sun, parent=True)[0]
    cmds.rotate(-50, 60, 0, sun_tr)  # from the upper left front: the shadow falls right and back
    cam, _ = cmds.camera(name="FlagCam", focalLength=35.0)
    cmds.move(0, 1.6, 9, cam)
    cmds.rotate(-6, 0, 0, cam)
    cmds.select(clear=True)
    return cam


def red(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] > 0.03) & (rgb[..., 0] > 2.5 * rgb[..., 1]) & (rgb[..., 0] > 2.5 * rgb[..., 2])


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def verify(root: Path) -> dict:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    install = cycles_render.find_install()
    if install is None:
        print("SKIP Cycles object flags: silica-cycles-render is not built")
        return {}
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    cam = build_scene(cmds)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False), ("aovCryptomatte", True),
                        ("exportLightGroups", False), ("enableDenoise", False), ("adaptiveSampling", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    def render(name: str, *, crypto: bool = False, keep_usd: bool = False) -> dict:
        out = root / "cycles" / name / "shot.exr"
        cycles_render.render_cycles_exr(str(out), width=W, height=H, spp=CYCLES_SPP, camera=cam, keep_exr=True,
                                        export_aovs=crypto, export_light_groups=False, denoise_png=False,
                                        image_format="exr", adaptive=False, keep_usd=keep_usd)
        state = dict(silica._LAST_RENDER_STATE)
        frame = {"rgb": read(oiiotool, out, "R,G,B"), "alpha": read(oiiotool, out, "A"), "state": state}
        if crypto:
            frame["crypto"] = Path(state["aov_exr_paths"]["cryptomatte"])
        return frame

    # Regions from the Cycles baseline: Cryptomatte rank 0 per prim, the Probe's shadow on the ground.
    base = {"cycles": render("baseline", crypto=True)}
    names = manifest(oiiotool, base["cycles"]["crypto"])
    ids = read(oiiotool, base["cycles"]["crypto"], "Cryptomatte00.R,Cryptomatte00.G,Cryptomatte00.B")
    hexes = np.vectorize(lambda v: f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}")(
        ids[:, :, 0].astype(np.float32))
    cover = ids[:, :, 1] > 0.95
    mask = {prim: (hexes == names[f"/{prim}"]) & cover for prim in ("Probe", "Ground", "Mirror", "Glass")}
    ground_lum = luminance(base["cycles"]["rgb"])[mask["Ground"]]
    shadow = mask["Ground"] & (luminance(base["cycles"]["rgb"]) < 0.3 * np.median(ground_lum))
    lit = mask["Ground"] & (luminance(base["cycles"]["rgb"]) > 0.7 * np.median(ground_lum))
    in_mirror = mask["Mirror"] & red(base["cycles"]["rgb"])
    in_glass = mask["Glass"] & red(base["cycles"]["rgb"])
    sizes = {"probe": int(mask["Probe"].sum()), "shadow": int(shadow.sum()), "mirror_probe": int(in_mirror.sum()),
             "glass_probe": int(in_glass.sum()), "lit_ground": int(lit.sum())}
    assert min(sizes.values()) >= 30, f"scene regions too small to measure: {sizes}"

    def metrics(frame: dict) -> dict:
        rgb = frame["rgb"]
        lum = luminance(rgb)
        return {
            "probe_red": float(red(rgb[mask["Probe"]]).mean()),          # the Probe seen by the camera
            "mirror_red": float(red(rgb[in_mirror]).mean()),             # ... in the mirror
            "glass_red": float(red(rgb[in_glass]).mean()),               # ... through the glass
            "shadow_ratio": float(lum[shadow].mean() / max(lum[lit].mean(), 1e-6)),  # 1 = no shadow
            "probe_lum": float(lum[mask["Probe"]].mean()),
            "probe_alpha": float(frame["alpha"][mask["Probe"]].mean()),
        }

    result = {"regions": sizes, "baseline": {e: metrics(f) for e, f in base.items()}, "switches": {}}
    for engine, m in result["baseline"].items():
        assert m["probe_red"] > 0.9 and m["mirror_red"] > 0.5 and m["glass_red"] > 0.5, (engine, m)
        assert m["shadow_ratio"] < 0.25, (engine, m)

    def switch(label: str, apply, undo, check, *, keep_usd=False) -> dict:
        apply()
        try:
            frames = {"cycles": render(label, keep_usd=keep_usd)}
        finally:
            undo()
        found = {engine: metrics(frame) for engine, frame in frames.items()}
        for engine, m in found.items():
            check(engine, m)
        result["switches"][label] = found
        return frames

    def set_attr(plug, value):
        return lambda: cmds.setAttr(plug, value)

    # Render stats on the Probe.
    def primary(engine, m):
        assert m["probe_red"] < 0.05, ("primaryVisibility off: Probe still seen", engine, m)
        assert m["mirror_red"] > 0.5 and m["shadow_ratio"] < 0.25, ("primaryVisibility off hid more", engine, m)

    frames = switch("primary_visibility", set_attr("ProbeShape.primaryVisibility", False),
                    set_attr("ProbeShape.primaryVisibility", True), primary, keep_usd=True)
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(frames["cycles"]["state"]["cycles"]["usd"])
    primvars = {p.GetPrimvarName(): p.Get() for p in UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/Probe")).GetPrimvars()
                if str(p.GetPrimvarName()).startswith("cycles:")}
    assert primvars == {"cycles:visibility:camera": False}, primvars
    assert not any(str(p.GetPrimvarName()).startswith("cycles:")
                   for p in UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/Ground")).GetPrimvars())
    objects = frames["cycles"]["state"]["cycles"]["stats"]["objects"]
    assert objects == {"ray_visibility": 2, "shadow_catchers": 0, "holdouts": 0}, objects  # Probe and Glass
    del stage

    def casts(engine, m):
        assert m["shadow_ratio"] > 0.8, ("castsShadows off: Probe shadow still there", engine, m)
        assert m["probe_red"] > 0.9, (engine, m)

    switch("casts_shadows", set_attr("ProbeShape.castsShadows", False), set_attr("ProbeShape.castsShadows", True),
           casts)

    def reflections(engine, m):
        assert m["mirror_red"] < 0.05, ("visibleInReflections off: Probe still in the mirror", engine, m)
        assert m["probe_red"] > 0.9 and m["glass_red"] > 0.5, (engine, m)

    switch("visible_in_reflections", set_attr("ProbeShape.visibleInReflections", False),
           set_attr("ProbeShape.visibleInReflections", True), reflections)

    def refractions(engine, m):
        assert m["glass_red"] < 0.05, ("visibleInRefractions off: Probe still behind the glass", engine, m)
        assert m["probe_red"] > 0.9 and m["mirror_red"] > 0.5, (engine, m)

    switch("visible_in_refractions", set_attr("ProbeShape.visibleInRefractions", False),
           set_attr("ProbeShape.visibleInRefractions", True), refractions)

    # The Render Settings shadow switch: no warning any more, and no shadow in either engine.
    def no_shadows(engine, m):
        assert m["shadow_ratio"] > 0.8, ("enableShadows off: shadow still there", engine, m)

    frames = switch("enable_shadows_off", set_attr(f"{g}.enableShadows", False), set_attr(f"{g}.enableShadows", True),
                    no_shadows)
    settings = frames["cycles"]["state"]["cycles"]["warnings"].get("render settings", [])
    assert not any("shadow" in w for w in settings), settings
    # Sequences and the background queue export their frames from a job: the switch goes with it.
    job = {**silica.read_render_settings(), "engine": "cycles", "output_dir": str(root / "sequence"),
           "name": "seq", "image_format": "png", "width": 64, "height": 36, "spp": 1, "enable_shadows": False}
    (root / "sequence").mkdir(parents=True, exist_ok=True)
    item = silica._export_sequence_frame(job, 1, None, cam)
    stage = Usd.Stage.Open(item["usd"])
    no_shadow = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/Mirror")).GetPrimvar("cycles:visibility:shadow")
    assert no_shadow and no_shadow.Get() is False, "a sequence frame ignores the Render Settings shadow switch"
    del stage
    Path(item["usd"]).unlink()

    # Holdout: black in both engines; Cycles cuts it out of the alpha too.
    cmds.addAttr("ProbeShape", longName="silicaHoldout", attributeType="bool")

    def holdout(engine, m):
        assert m["probe_lum"] < 0.01, ("holdout: Probe not black", engine, m)
        assert m["shadow_ratio"] < 0.25, ("holdout: Probe lost its shadow", engine, m)
        assert m["probe_alpha"] < 0.02, ("holdout: Probe not cut out of the alpha", m)

    frames = switch("holdout", set_attr("ProbeShape.silicaHoldout", True), set_attr("ProbeShape.silicaHoldout", False),
                    holdout)
    assert frames["cycles"]["state"]["cycles"]["stats"]["objects"]["holdouts"] == 1

    # Shadow catcher on the Ground, over a transparent background.
    cmds.select("Ground", replace=True)
    silica.create_shadow_catcher()
    cmds.setAttr(f"{g}.transparentBackground", True)
    try:
        frames = {"cycles": render("shadow_catcher")}
    finally:
        cmds.setAttr(f"{g}.transparentBackground", False)
        cmds.sets("Ground", edit=True, forceElement="GroundMtlSG")
    cy = frames["cycles"]
    assert cy["state"]["cycles"]["stats"]["objects"]["shadow_catchers"] == 1
    assert not any("shadow catcher" in w for w in cy["state"]["cycles"]["warnings"].get("scene", []))
    baseline_lum = luminance(base["cycles"]["rgb"])
    catcher = {
        "cycles_shadow_alpha": float(cy["alpha"][shadow].mean()),
        "cycles_lit_alpha": float(cy["alpha"][lit].mean()),
        "cycles_lit_lum": float(luminance(cy["rgb"])[lit].mean()),
        "cycles_probe_red": float(red(cy["rgb"][mask["Probe"]]).mean()),
        "baseline_shadow_density": float(1.0 - baseline_lum[shadow].mean() / max(baseline_lum[lit].mean(), 1e-6)),
    }
    result["switches"]["shadow_catcher"] = catcher
    assert catcher["cycles_lit_alpha"] < 0.05 and catcher["cycles_lit_lum"] < 0.01, catcher  # lit catcher vanishes
    assert catcher["cycles_shadow_alpha"] > 0.6, catcher
    assert abs(catcher["cycles_shadow_alpha"] - catcher["baseline_shadow_density"]) < 0.15, catcher
    assert catcher["cycles_probe_red"] > 0.9, catcher  # the Probe itself renders as before

    # Serve mode (Auto-IPR): a render stat switched in place, then back, matches per-process renders.
    from cycles_preview import CyclesPreviewSession

    session = CyclesPreviewSession()
    served = {}
    # Each step edits the scene in place from the previous one; the hidden catcher must not turn
    # the film into shadow catcher passes (the driver ignores flags on hidden objects).
    steps = (
        ("baseline", lambda: None, {"ray_visibility": 1, "shadow_catchers": 0, "holdouts": 0}),  # Glass: no shadow
        ("camera_off", set_attr("ProbeShape.primaryVisibility", False),
         {"ray_visibility": 2, "shadow_catchers": 0, "holdouts": 0}),
        ("holdout", lambda: (cmds.setAttr("ProbeShape.primaryVisibility", True),
                             cmds.setAttr("ProbeShape.silicaHoldout", True)),
         {"ray_visibility": 1, "shadow_catchers": 0, "holdouts": 1}),
        ("catcher", lambda: (cmds.setAttr("ProbeShape.silicaHoldout", False),
                             cmds.sets("Ground", edit=True, forceElement="Silica_ShadowCatcher_SG")),
         {"ray_visibility": 1, "shadow_catchers": 1, "holdouts": 0}),
        ("catcher_hidden", set_attr("Ground.visibility", False),
         {"ray_visibility": 1, "shadow_catchers": 0, "holdouts": 0}),
        ("baseline_again", lambda: (cmds.setAttr("Ground.visibility", True),
                                    cmds.sets("Ground", edit=True, forceElement="GroundMtlSG")),
         {"ray_visibility": 1, "shadow_catchers": 0, "holdouts": 0}),
    )
    try:
        for step, (label, edit, objects) in enumerate(steps):
            edit()
            workspace = TemporaryDirectory(dir=root)
            cmd, env, meta = cycles_render.prepare_cycles_job(
                str(Path(workspace.name) / "ipr.exr"), width=W // 2, height=H // 2, spp=4, camera=cam,
                adaptive=False, denoise_png=False, export_aovs=False, export_light_groups=False, warn_once=True,
                keep_usd=True, usd_path=session.stage_path())
            try:
                kept, single = Path(workspace.name) / "kept.exr", Path(workspace.name) / "single.exr"
                stats = Path(workspace.name) / "single.json"
                reply = session.render(cycles_render.command_for(meta, exr=kept), env, threading.Event(),
                                       assets=meta["cycles"]["assets"])
                assert reply is not None and reply.status == "ok", (label, reply, session.log_tail())
                assert reply.updated == (step > 0), (label, reply)
                subprocess.run([*cycles_render.command_for(meta, exr=single), "--stats", str(stats)], env=env,
                               check=True, capture_output=True)
                found = json.loads(stats.read_text())["objects"]
                assert found == objects, (label, found)
                a, b = read(oiiotool, kept, "R,G,B"), read(oiiotool, single, "R,G,B")
                alpha_diff = float(np.abs(read(oiiotool, kept, "A") - read(oiiotool, single, "A")).max())
                diff = float(np.abs(a - b).max())
                assert diff < 1e-4 * max(1.0, float(b.max())) and alpha_diff < 1e-4, (label, diff, alpha_diff)
                served[label] = {"probe_red": float(red(a[mask["Probe"][::2, ::2]]).mean()),
                                 "max_diff_vs_single": diff, "objects": found}
            finally:
                Path(meta["usd"]).unlink(missing_ok=True)
                workspace.cleanup()
    finally:
        session.close()
        cmds.setAttr("ProbeShape.primaryVisibility", True)
        cmds.setAttr("ProbeShape.silicaHoldout", False)
        cmds.setAttr("Ground.visibility", True)
        cmds.sets("Ground", edit=True, forceElement="GroundMtlSG")
    assert served["camera_off"]["probe_red"] < 0.1 and served["holdout"]["probe_red"] < 0.1, served
    assert min(served[k]["probe_red"] for k in ("baseline", "catcher", "baseline_again")) > 0.8, served
    result["serve"] = served
    return result


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-flags-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            found = verify(root)
            if found:
                print("PASS Cycles object flags " + json.dumps(found, default=str))
        finally:
            maya.standalone.uninitialize()
