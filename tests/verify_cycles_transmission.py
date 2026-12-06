"""Transmission of standardSurface / aiStandardSurface / openPBRSurface in Cycles against Arnold (kick).

Renders sweep-rig scenes (tests/attribute_sweep.py: an orthographic 160 px view of a sphere on a grey ground, or
of an eye: a transmissive cornea shell over a white sclera sphere with a brown iris and a black pupil disc) in
Cycles (Metal, one serve session) and compares them with the stored Arnold render, block-wise (10 x 10 pixel means,
which averages the render noise and the caustic-like glints):
  * the lit mean luminance ratio inside the sphere (r < 0.85) and its per-channel ratios (hue),
  * the same for the ground shadow (ground blocks Arnold darkens below 0.85 of its open level), which is where
    Cycles' glass used to block the light that Arnold's caustic-free transparency lets through,
  * the mean block-wise relative error inside the sphere.
Cases: the eye (IOR 1.376, clear and slightly tinted, dome and a distant light), coloured glass, translucent
plastic (transmission 0.5 over a coloured base: the transmission colour must not leak into the base), thin-walled
leaf and glass, OpenPBR, and a control without transmission. The sphere means leave out the glint blocks.
transmissionExtraRoughness is not mapped (see the "Transmission" section: it lit the sphere 4-12x).

Known differences (see the "Transmission" section of cycles_materials.py): the glass lobe's ground bounce comes
through the glass in Cycles (Arnold's diffuse rays see lights, not geometry, through glass); the inner surface
glints of an eye are brighter in Cycles; thin-walled reflection is lower; the bands below say how far.

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_transmission.py.
The normal run reads that reference without invoking kick.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
import attribute_sweep as sweep

REFERENCE = Path(__file__).stem
SIZE, SPP, ARNOLD_AA = 160, 64, 16
BLOCK = 10
SHADOW_LEVEL = 0.85          # ground blocks Arnold darkens below this fraction of its open-ground level
SHADOW_MIN_BLOCKS = 3
GLINT = 2.5
# Measured on 6 Dec 2026 (kick 7.5.4): sphere mean 0.95-1.02 on every case without a bright ground behind a glass
# shell, per-channel 0.92-1.02, shadow 0.97-1.02, block error 0.005-0.07; the bands keep about 1.5x headroom for Metal
# run-to-run noise. Cycles/Arnold before this mapping, same rig: coloured glass 1.5 (RGB 1.15 1.68 2.19), a half
# transmissive coloured plastic RGB 0.80 1.60 1.62, the ground shadow of any clear glass 0.3-0.7 and noisy, an eye
# 0.73-0.87 with a speckled iris (p95 error 1.7 x the value).
DEFAULT = dict(ratio=(0.92, 1.08), shadow=(0.95, 1.05), channel=(0.90, 1.10), error=0.10)
# The eye over a grey ground: Arnold's diffuse rays see the lights through the cornea but not the ground below it,
# Cycles' (a Transparent BSDF) see the ground too, so the iris and the sclera take its bounce: +22 % under a dome
# (the lower half of the eye, up to 4x where Arnold is darkest), +7 % under a distant light; with a black ground
# (eye_no_ground_dome) the eye matches within 1 %. The same excess shows as +10 % in the ground shadow.
EYE_GROUND = dict(ratio=(1.05, 1.35), shadow=(1.00, 1.20), channel=(1.05, 1.35), error=0.60)
EYE_LIGHT = dict(ratio=(0.95, 1.15), shadow=(0.95, 1.15), channel=(0.95, 1.15), error=0.25)
BANDS: dict = {
    "eye_clear_dome": EYE_GROUND,
    "eye_tint_dome": EYE_GROUND,
    "eye_openpbr_dome": EYE_GROUND,
    "eye_standard_surface_dome": EYE_GROUND,
    "eye_clear_distant_30": EYE_LIGHT,
    "eye_clear_distant_70": EYE_LIGHT,
    "eye_no_ground_dome": dict(ratio=(0.96, 1.04), channel=(0.95, 1.05), error=0.05),
    "thin_leaf_distant_70": dict(ratio=(0.92, 1.15), channel=(0.90, 1.15), error=0.12),
    # Rough glass under a directional light: the inner (back) surface is smooth (see _author_glass), which removes the
    # light Cycles sampled through the wall (1.5x / 3.6x Arnold before) and, with it, some of the inner reflection:
    # a distant light 30 degrees off the view leaves a roughness 0.2 sphere 14 % dark (0.65 on the plain sweep rig
    # means, which include the sun's halo blocks), the dome 3-9 % dark.
    "glass_rough_distant_30": dict(ratio=(0.78, 0.95), channel=(0.78, 0.95), error=0.22),
    "glass_rough_distant_70": dict(ratio=(0.95, 1.12), channel=(0.95, 1.12), error=0.25),
    "glass_frosted_dome": dict(ratio=(0.88, 1.00), channel=(0.88, 1.00), error=0.10),
    "glass_frosted_distant_70": dict(ratio=(0.95, 1.12), channel=(0.95, 1.12), error=0.22),
    "glass_rough_back_light": dict(ratio=(0.95, 1.08), channel=(0.95, 1.08), error=0.15),
    "glass_frosted_back_light": dict(ratio=(0.95, 1.12), channel=(0.95, 1.12), error=0.30),
    "control_no_transmission_dome": dict(ratio=(0.96, 1.04), shadow=(0.96, 1.05), channel=(0.96, 1.04), error=0.05),
}

GREY = [0.5, 0.5, 0.5]
TC1, TC2, BASEC, SAT = [0.8, 0.5, 0.3], [0.2, 0.9, 0.4], [0.6, 0.1, 0.1], [0.1, 0.3, 0.9]
EYE = {"transmission": 1.0, "specularIOR": 1.376}
CASES: dict = {}


def case(name, node, rig, lighting, attrs):
    CASES[name] = (node, rig, lighting, attrs)


AI = "aiStandardSurface"
OPB = "openPBRSurface"
for light in ("dome", "distant_30", "distant_70"):
    case(f"eye_clear_{light}", AI, "eye", light, {**EYE, "specularRoughness": 0.0})
case("eye_tint_dome", AI, "eye", "dome", {**EYE, "specularRoughness": 0.02, "transmissionColor": [0.93, 0.97, 1.0]})
case("eye_no_ground_dome", AI, "eye_dark", "dome", {**EYE, "specularRoughness": 0.0})
case("eye_openpbr_dome", OPB, "eye", "dome", {"transmissionWeight": 1.0, "specularIOR": 1.376,
                                              "specularRoughness": 0.0})
case("eye_standard_surface_dome", "standardSurface", "eye", "dome", {**EYE, "specularRoughness": 0.0})
case("glass_clear_dome", AI, "sphere", "dome", {"transmission": 1.0, "specularRoughness": 0.0})
case("glass_clear_distant_30", AI, "sphere", "distant_30", {"transmission": 1.0, "specularRoughness": 0.0})
case("glass_rough_dome", AI, "sphere", "dome", {"transmission": 1.0, "specularRoughness": 0.2})
case("glass_tint_dome", AI, "sphere", "dome", {"transmission": 1.0, "specularRoughness": 0.05,
                                                "transmissionColor": TC1})
case("glass_tint_distant_30", AI, "sphere", "distant_30", {"transmission": 1.0, "specularRoughness": 0.05,
                                                            "transmissionColor": TC2})
case("glass_openpbr_tint_dome", OPB, "sphere", "dome", {"transmissionWeight": 1.0, "specularRoughness": 0.05,
                                                         "transmissionColor": TC1})
case("glass_rough_distant_30", AI, "sphere", "distant_30", {"transmission": 1.0, "specularRoughness": 0.2})
case("glass_rough_distant_70", AI, "sphere", "distant_70", {"transmission": 1.0, "specularRoughness": 0.2})
case("glass_frosted_dome", AI, "sphere", "dome", {"transmission": 1.0, "specularRoughness": 0.4})
case("glass_frosted_distant_70", AI, "sphere", "distant_70", {"transmission": 1.0, "specularRoughness": 0.4})
case("glass_slightly_rough_back_light", AI, "sphere", "back_light", {"transmission": 1.0, "specularRoughness": 0.05})
case("glass_rough_back_light", AI, "sphere", "back_light", {"transmission": 1.0, "specularRoughness": 0.2})
case("glass_frosted_back_light", AI, "sphere", "back_light", {"transmission": 1.0, "specularRoughness": 0.4})
case("glass_tint_back_light", AI, "sphere", "back_light", {"transmission": 1.0, "specularRoughness": 0.05,
                                                            "transmissionColor": TC1})
case("thin_glass_distant_70", AI, "sphere", "distant_70", {"transmission": 1.0, "specularRoughness": 0.1,
                                                            "thinWalled": True})
case("plastic_half_dome", AI, "sphere", "dome", {"transmission": 0.5, "specularRoughness": 0.1,
                                                  "transmissionColor": SAT, "baseColor": BASEC})
case("plastic_third_distant_30", AI, "sphere", "distant_30", {"transmission": 0.3, "specularRoughness": 0.1})
case("base_colour_under_clear_dome", AI, "sphere", "dome", {"transmission": 1.0, "specularRoughness": 0.05,
                                                             "baseColor": BASEC})
case("thin_glass_dome", AI, "sphere", "dome", {"transmission": 1.0, "specularRoughness": 0.1, "thinWalled": True})
case("thin_leaf_dome", AI, "sphere", "dome", {"transmission": 0.6, "specularRoughness": 0.5, "thinWalled": True,
                                               "baseColor": [0.15, 0.5, 0.1], "transmissionColor": [0.4, 0.8, 0.1]})
case("thin_leaf_distant_70", AI, "sphere", "distant_70", {"transmission": 0.6, "specularRoughness": 0.5,
                                                           "thinWalled": True, "baseColor": [0.15, 0.5, 0.1],
                                                           "transmissionColor": [0.4, 0.8, 0.1]})
case("thin_openpbr_dome", OPB, "sphere", "dome", {"transmissionWeight": 1.0, "specularRoughness": 0.1,
                                                   "geometryThinWalled": True})
case("control_no_transmission_dome", AI, "sphere", "dome", {"transmission": 0.0, "specularRoughness": 0.05,
                                                             "baseColor": [0.02, 0.02, 0.02]})


def blocks(rgb):
    """10 x 10 pixel block means of the RGB channels, shape (n, n, 3)."""
    rgb = np.asarray(rgb, dtype=np.float64)[..., :3]
    n = SIZE // BLOCK
    return rgb[:n * BLOCK, :n * BLOCK].reshape(n, BLOCK, n, BLOCK, 3).mean(axis=(1, 3))


def radius(table):
    """Distance of every block centre from the sphere centre, in sphere radii."""
    rig = table["rig"]
    n = SIZE // BLOCK
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    x = ((j + 0.5) / n - 0.5) * float(rig["ortho_width"])
    y = (0.5 - (i + 0.5) / n) * float(rig["ortho_width"])
    return np.sqrt(x * x + y * y) / float(rig["sphere_radius"])


def compare(cycles, reference, r):
    """(sphere luma ratio, per-channel ratios, shadow luma ratio or None, block error) of Cycles against Arnold.

    The sphere means leave out the glint blocks, those where either image is above GLINT times the 90th percentile of
    Arnold's sphere luminance: a light's reflection in a slightly rough sphere is two or three blocks that
    differ by a light-size factor in both directions (also without transmission) and would hide the glass."""
    c, k = np.asarray(cycles, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    luma = np.asarray(sweep.REC709_LUMA)
    k_luma, c_luma = k @ luma, c @ luma
    sphere = r < 0.85
    inside = sphere & (np.maximum(k_luma, c_luma) <= GLINT * np.percentile(k_luma[sphere], 90))
    ratio = float(c_luma[inside].mean() / k_luma[inside].mean())
    channels = tuple(float(c[inside][:, i].mean() / k[inside][:, i].mean()) for i in range(3))
    error = float((np.abs(c[inside] - k[inside]) / np.maximum(k[inside], 0.15 * k[inside].mean(axis=0))).mean())
    ground = r > 1.15
    level = float(np.percentile(k_luma[ground], 90))
    shadow = ground & (k_luma < SHADOW_LEVEL * level)
    shadow_ratio = float(c_luma[shadow].mean() / k_luma[shadow].mean()) if shadow.sum() >= SHADOW_MIN_BLOCKS else None
    return ratio, channels, shadow_ratio, error


def verify(cmds, root, args):
    import cycles_preview
    import cycles_render
    import silica_maya
    import silica_pipeline as pipeline

    table = sweep.load_case_table()
    # A back light 35 degrees above the ground, 160 degrees from the view axis (the sweep table's lights are front
    # and side lights; frosted glass lit from behind is where a rough inner surface matters most).
    table["lightings"]["back_light"] = {"kind": "directional", "angle_from_view_deg": 160.0, "elevation_deg": 35.0,
                                        "intensity": 2.5, "color": [1.0, 1.0, 1.0]}
    oiiotool = args.oiiotool or pipeline.find_tool("oiiotool", sweep.DEFAULT_OIIOTOOL_FALLBACKS)
    assert oiiotool, "oiiotool not found"
    install = cycles_render.require_install()
    dome_hdr, ies = root / "sweep_dome.hdr", root / "sweep_fixture.ies"
    asset_hashes = {str(dome_hdr): sweep.write_dome_hdr(dome_hdr), str(ies): sweep.write_ies_fixture(ies)}
    refresh = arnold_reference.refresh_requested()
    import arnold_reference as reference_module

    mtoa_version = str(cmds.pluginInfo("mtoa", q=True, version=True) or "unknown")
    inside = radius(table)
    measured, stored = {}, {}
    session = cycles_preview.CyclesPreviewSession()
    try:
        for name, (node, rig, lighting, attrs) in CASES.items():
            spec = table["nodes"][node]
            merged = {**dict(spec.get("base_attrs") or {}), **attrs}
            sweep_case = sweep.SweepCase(case_id=name, node=node, maya_type=spec["maya_type"], category="surface",
                                         rig=rig, attribute="transmission", level="check", value=None,
                                         lighting=lighting, attrs=merged)
            case_dir = root / name
            case_dir.mkdir(exist_ok=True)
            cam, cam_shape, missing = sweep._build_case_scene(cmds, silica_maya, sweep_case, table,
                                                              dome_hdr=dome_hdr, ies_file=ies, vdb_dir=None)
            assert not missing, (name, missing)
            if refresh:
                kick_rgb, *_ = sweep._render_kick_case(
                    cmds, cam_shape, case_dir, reference_module, pipeline, size=SIZE, aa=ARNOLD_AA, kick=args.kick,
                    mtoa_version=mtoa_version, cache_dir=None, asset_hashes=asset_hashes, oiiotool=oiiotool,
                    is_volume=False, keep_exr=False)
                stored[name] = blocks(kick_rgb).tolist()
            cycles_rgb, _, _, warnings, _ = sweep._render_cycles_case(
                cmds, session, install, cycles_render, pipeline, cam, case_dir, size=SIZE, spp=SPP, device="METAL",
                oiiotool=oiiotool, keep_exr=False, keep_usd=False)
            assert not warnings.get("materials"), (name, warnings)
            measured[name] = blocks(cycles_rgb)
    finally:
        session.close()

    if refresh:
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, stored, {**meta, "size": SIZE, "aa": ARNOLD_AA, "block": BLOCK})
        print(f"Stored Arnold reference for {sorted(stored)}")
        reference = stored
    else:
        reference = arnold_reference.load(REFERENCE, required_cases=CASES)
    failures = []
    for name in CASES:
        ratio, channels, shadow, error = compare(measured[name], np.asarray(reference[name]), inside)
        bands = {**DEFAULT, **BANDS.get(name, {})}
        ok = (bands["ratio"][0] <= ratio <= bands["ratio"][1] and error <= bands["error"]
              and all(bands["channel"][0] <= value <= bands["channel"][1] for value in channels)
              and (shadow is None or bands["shadow"][0] <= shadow <= bands["shadow"][1]))
        rgb = " ".join(f"{value:.3f}" for value in channels)
        shadow_text = "none" if shadow is None else f"{shadow:.3f}"
        print(f"{'PASS' if ok else 'FAIL'} {name}: Cycles/Arnold sphere mean {ratio:.3f} (RGB {rgb}), "
              f"shadow {shadow_text}, block error {error:.3f}")
        if not ok:
            failures.append(name)
    assert not failures, f"transmission differs from Arnold: {failures}"
    print("PASS Cycles transmission matches Arnold on every case")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-transmission-") as scratch:
        root = Path(scratch).resolve()
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            verify(cmds, root, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
