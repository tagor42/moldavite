"""Coat of standardSurface / aiStandardSurface / openPBRSurface in Cycles against Arnold (kick).

Renders sweep-rig spheres (tests/attribute_sweep.py: orthographic sphere on a grey ground, 160 px) in Cycles
(Metal, one serve session) and compares the lit-sphere luminance with the stored Arnold render: mean ratio,
per-channel ratios (hue), the ratio of the outer ring of the sphere (the rim, where the coat colour's angle
dependence shows) and block-wise error. The cases cover coat_affect_color (base colour raised to the power
1 + coat * affect), coat_affect_roughness, the coat colour of both shaders (Standard Surface multiplies at
every angle, OpenPBR with a mild angle dependence), OpenPBR coat darkening, and a coat over the subsurface
lobe (Standard Surface, subsurface weight 0.5, separate diffuse and subsurface colours; OpenPBR skin, whose
subsurface albedo the coat darkens).

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_coat.py.
The normal run reads that reference without invoking kick.
Constants: the "Coat" section of cycles_materials.py (COAT_TINT_ANGLE, coat_darkened, coat_roughened).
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
# Measured on 6 Dec 2026 (the nine cases but the OpenPBR skin, see WIDER): lit mean ratio 0.992-1.004, rim ratio 0.989-1.006, worst per-channel mean
# 0.990-1.004, worst 10 x 10 block error 0.015. The limits keep about 3x headroom for Metal run-to-run noise.
RATIO_BAND = (0.97, 1.03)
RIM_BAND = (0.96, 1.04)
MAX_BLOCK_ERROR = 0.05
CHANNEL_BAND = (0.96, 1.04)
# The OpenPBR skin carries the subsurface model's own residual (uncoated, the same sphere is 0.985-1.020 per
# channel, verify_cycles_subsurface.py); coat 0.6 adds about 2 %. Measured 1.024 (RGB 1.009 1.030 1.041), rim
# 1.044, block error 0.034; without the subsurface darkening it was 1.16.
WIDER = {"openpbr_coat_over_subsurface": dict(ratio=(0.96, 1.06), rim=(0.95, 1.08), channel=(0.95, 1.07))}

SKIN, SKIN_RADIUS = [0.9, 0.55, 0.45], [1.0, 0.35, 0.2]
RUST = [0.6, 0.3, 0.2]
CASES = {
    "affect_colour": ("aiStandardSurface", "distant_30",
                      {"coat": 1.0, "coatAffectColor": 1.0, "baseColor": RUST}),
    "affect_colour_half": ("aiStandardSurface", "dome",
                           {"coat": 0.5, "coatAffectColor": 1.0, "baseColor": RUST}),
    "affect_roughness": ("aiStandardSurface", "distant_70",
                         {"coat": 1.0, "coatRoughness": 0.6, "coatAffectRoughness": 1.0, "specularRoughness": 0.1}),
    "coat_colour": ("aiStandardSurface", "distant_30",
                    {"coat": 1.0, "coatColor": [0.2, 0.3, 1.0]}),
    "coat_colour_orange_dome": ("aiStandardSurface", "dome",
                                {"coat": 1.0, "coatColor": [0.9, 0.5, 0.2]}),
    "openpbr_darkening": ("openPBRSurface", "distant_30",
                          {"coatWeight": 1.0, "coatDarkening": 1.0, "baseColor": RUST, "specularWeight": 0.0}),
    "openpbr_darkening_half": ("openPBRSurface", "dome",
                               {"coatWeight": 0.75, "coatDarkening": 0.5, "baseColor": RUST, "specularWeight": 0.0}),
    "openpbr_coat_colour": ("openPBRSurface", "distant_30",
                            {"coatWeight": 1.0, "coatColor": [0.2, 0.3, 1.0], "specularWeight": 0.0}),
    "coat_over_subsurface": ("aiStandardSurface", "distant_30",
                             {"subsurface": 0.5, "subsurfaceScale": 0.06, "baseColor": [0.4, 0.3, 0.3],
                              "subsurfaceColor": SKIN, "subsurfaceRadius": SKIN_RADIUS, "coat": 1.0,
                              "coatAffectColor": 0.5, "coatColor": [0.9, 0.7, 0.5]}),
    # OpenPBR darkens the subsurface albedo under the coat like the diffuse one (default darkening 1).
    "openpbr_coat_over_subsurface": ("openPBRSurface", "dome",
                                     {"subsurfaceWeight": 1.0, "subsurfaceRadius": 0.06, "subsurfaceColor": SKIN,
                                      "subsurfaceRadiusScale": SKIN_RADIUS, "coatWeight": 0.6,
                                      "coatRoughness": 0.15}),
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
                                   rig="sphere", attribute="coat", level="check", value=None,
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
        bands = {"ratio": RATIO_BAND, "rim": RIM_BAND, "channel": CHANNEL_BAND, **WIDER.get(name, {})}
        ok = (bands["ratio"][0] <= ratio <= bands["ratio"][1] and bands["rim"][0] <= rim <= bands["rim"][1]
              and error <= MAX_BLOCK_ERROR
              and all(bands["channel"][0] <= value <= bands["channel"][1] for value in channels))
        rgb = " ".join(f"{value:.3f}" for value in channels)
        print(f"{'PASS' if ok else 'FAIL'} {name}: Cycles/Arnold lit mean {ratio:.3f} (RGB {rgb}), rim {rim:.3f}, "
              f"block error {error:.3f}")
        if not ok:
            failures.append(name)
    assert not failures, f"coat differs from Arnold: {failures}"
    print("PASS Cycles coat matches Arnold on every case")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-coat-") as scratch:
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
