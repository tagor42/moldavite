"""Sheen of standardSurface / aiStandardSurface and fuzz of openPBRSurface in Cycles against Arnold (kick).

Renders sweep-rig spheres (tests/attribute_sweep.py: orthographic sphere on a grey ground, 160 px) in Cycles
(Metal, one serve session) and compares the lit-sphere luminance with the stored Arnold render: mean ratio,
per-channel ratios (hue), the ratio of the outer ring of the sphere (the rim, where sheen lives) and block-wise
error. The cases are the character regime: cloth (cotton, velvet, felt, a coloured sheen), skin with a light
sheen over the subsurface lobe, a coat over sheen, sheen fading with metalness, and OpenPBR fuzz (white, tinted,
over skin). Standard Surface sheen matches on albedo, not lobe shape: Arnold's Charlie-style lobe is dark where the
normal is the half vector, Cycles' Zeltner lobe is not, so a directional light (distant_30, distant_70) leaves
a residual that a dome does not (see the "Sheen" section of cycles_materials.py).

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_sheen.py.
The normal run reads that reference without invoking kick.
Constants: the "Sheen" section of cycles_materials.py (SHEEN_ROUGHNESS_POLY, SHEEN_GAIN, sheen_base_gain).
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
BLOCK = 10            # luminance is compared in 10 x 10 pixel blocks, which averages the render noise
# Measured on 6 Dec 2026: lit mean ratio 0.98-1.02 on every dome and distant_70 case but the felt, rim ratio
# 0.98-1.02, worst per-channel mean 0.97-1.03, worst block error 0.055 (dark velvet: relative to a small value).
# The limits keep about 2x headroom for Metal run-to-run noise.
RATIO_BAND = (0.96, 1.04)
RIM_BAND = (0.95, 1.05)
MAX_BLOCK_ERROR = 0.08
CHANNEL_BAND = (0.95, 1.05)
# Directional lights: Arnold's sheen lobe has a dark spot where the normal is the half vector and is brighter between
# that spot and the terminator; Cycles' lobe has neither (the shapes differ, the albedo is matched). A distant light
# 30 degrees off the view leaves the sheen 10 % short on a dark blue cloth (rim 14 %), 70 degrees 3 % over on rough
# felt. Both keep their block error within 0.13.
WIDER = {
    "felt_rough_distant_70": dict(ratio=(0.96, 1.07), error=0.17),
    "blue_cloth_distant_30": dict(ratio=(0.86, 1.04), rim=(0.80, 1.05), channel=(0.84, 1.05), error=0.16),
}

SKIN, SKIN_RADIUS = [0.9, 0.55, 0.45], [1.0, 0.35, 0.2]
CLOTH = {"specular": 0.5, "specularRoughness": 0.5}
SKIN_BASE = {"subsurface": 0.7, "subsurfaceScale": 0.06, "baseColor": [0.8, 0.55, 0.45], "subsurfaceColor": SKIN,
             "subsurfaceRadius": SKIN_RADIUS, "specular": 0.5, "specularRoughness": 0.4}
CASES = {
    "cotton_dome": ("aiStandardSurface", "dome",
                    {**CLOTH, "baseColor": [0.7, 0.7, 0.65], "sheen": 1.0, "sheenRoughness": 0.3}),
    "velvet_red_dome": ("aiStandardSurface", "dome",
                        {**CLOTH, "baseColor": [0.35, 0.02, 0.05], "sheen": 1.0, "sheenRoughness": 0.3}),
    "velvet_coloured_sheen_dome": ("aiStandardSurface", "dome",
                                   {**CLOTH, "baseColor": [0.35, 0.02, 0.05], "sheen": 1.0, "sheenRoughness": 0.4,
                                    "sheenColor": [0.9, 0.3, 0.3]}),
    "felt_rough_distant_70": ("aiStandardSurface", "distant_70",
                              {**CLOTH, "baseColor": [0.25, 0.25, 0.25], "sheen": 1.0, "sheenRoughness": 0.8}),
    "blue_cloth_distant_30": ("aiStandardSurface", "distant_30",
                              {**CLOTH, "baseColor": [0.05, 0.1, 0.4], "sheen": 1.0, "sheenRoughness": 0.4,
                               "sheenColor": [0.3, 0.4, 0.9]}),
    "dark_sheen_colour_dome": ("aiStandardSurface", "dome",
                               {"specular": 0.0, "baseColor": [0.5, 0.5, 0.5], "sheen": 1.0, "sheenRoughness": 1.0,
                                "sheenColor": [0.3, 0.3, 0.3]}),
    "standard_surface_cloth_dome": ("standardSurface", "dome",
                                    {**CLOTH, "baseColor": [0.3, 0.5, 0.3], "sheen": 0.5, "sheenRoughness": 0.6}),
    "skin_sheen_dome": ("aiStandardSurface", "dome", {**SKIN_BASE, "sheen": 0.3, "sheenRoughness": 0.3}),
    "skin_sheen_distant_70": ("aiStandardSurface", "distant_70", {**SKIN_BASE, "sheen": 0.3, "sheenRoughness": 0.6}),
    "coat_over_sheen_dome": ("aiStandardSurface", "dome",
                             {**CLOTH, "baseColor": [0.05, 0.1, 0.4], "coat": 1.0, "coatRoughness": 0.1,
                              "sheen": 0.5, "sheenRoughness": 0.5}),
    "sheen_fades_with_metalness_dome": ("aiStandardSurface", "dome",
                                        {"specular": 0.0, "metalness": 0.5, "baseColor": [0.5, 0.5, 0.5],
                                         "specularRoughness": 0.5, "sheen": 1.0, "sheenRoughness": 1.0}),
    "openpbr_fuzz_dome": ("openPBRSurface", "dome",
                          {"baseColor": [0.4, 0.3, 0.3], "fuzzWeight": 1.0, "fuzzRoughness": 0.6}),
    "openpbr_fuzz_tint_distant_30": ("openPBRSurface", "distant_30",
                                     {"specularWeight": 0.0, "baseColor": [0.5, 0.5, 0.5], "fuzzWeight": 1.0,
                                      "fuzzRoughness": 1.0, "fuzzColor": [0.5, 0.3, 0.2]}),
    "openpbr_fuzz_skin_dome": ("openPBRSurface", "dome",
                               {"subsurfaceWeight": 1.0, "subsurfaceRadius": 0.06, "subsurfaceColor": SKIN,
                                "subsurfaceRadiusScale": SKIN_RADIUS, "fuzzWeight": 0.3, "fuzzRoughness": 0.5}),
}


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
    """(lit-block luma ratio, per-channel ratios, rim ratio, mean block-wise relative error) of Cycles
    against Arnold. The channels catch a hue shift; the rim ring (0.65-0.85 of the radius) catches an angle
    dependence the centre does not show."""
    c, k = np.asarray(cycles, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    luma = np.asarray(sweep.REC709_LUMA)
    k_luma, c_luma = k @ luma, c @ luma
    inside = r < 0.85
    lit = inside & (k_luma > 0.05 * np.percentile(k_luma[inside], 90))
    ratio = float(c_luma[lit].mean() / k_luma[lit].mean())
    channels = tuple(float(c[lit][:, i].mean() / k[lit][:, i].mean()) for i in range(3))
    rim = lit & (r > 0.65)
    rim_ratio = float(c_luma[rim].mean() / k_luma[rim].mean())
    error = float((np.abs(c[lit] - k[lit]) / np.maximum(k[lit], 0.15 * k[lit].mean(axis=0))).mean())
    return ratio, channels, rim_ratio, error


def verify(cmds, root, args):
    import cycles_preview
    import cycles_render
    import silica_maya
    import silica_pipeline as pipeline

    table = sweep.load_case_table()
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
        for name, (node, lighting, attrs) in CASES.items():
            spec = table["nodes"][node]
            merged = {**dict(spec.get("base_attrs") or {}), **attrs}
            case = sweep.SweepCase(case_id=name, node=node, maya_type=spec["maya_type"], category="surface",
                                   rig="sphere", attribute="sheen", level="check", value=None,
                                   lighting=lighting, attrs=merged)
            case_dir = root / name
            case_dir.mkdir(exist_ok=True)
            cam, cam_shape, missing = sweep._build_case_scene(cmds, silica_maya, case, table, dome_hdr=dome_hdr,
                                                              ies_file=ies, vdb_dir=None)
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
        ratio, channels, rim, error = compare(measured[name], np.asarray(reference[name]), inside)
        bands = {"ratio": RATIO_BAND, "rim": RIM_BAND, "channel": CHANNEL_BAND, "error": MAX_BLOCK_ERROR,
                 **WIDER.get(name, {})}
        ok = (bands["ratio"][0] <= ratio <= bands["ratio"][1] and bands["rim"][0] <= rim <= bands["rim"][1]
              and error <= bands["error"]
              and all(bands["channel"][0] <= value <= bands["channel"][1] for value in channels))
        rgb = " ".join(f"{value:.3f}" for value in channels)
        print(f"{'PASS' if ok else 'FAIL'} {name}: Cycles/Arnold lit mean {ratio:.3f} (RGB {rgb}), rim {rim:.3f}, "
              f"block error {error:.3f}")
        if not ok:
            failures.append(name)
    assert not failures, f"sheen differs from Arnold: {failures}"
    print("PASS Cycles sheen matches Arnold on every case")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-sheen-") as scratch:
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
