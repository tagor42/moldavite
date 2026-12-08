"""Subsurface lobe of standardSurface / aiStandardSurface / openPBRSurface in Cycles against Arnold (kick).

Renders a few sweep-rig spheres (tests/attribute_sweep.py: orthographic sphere on a grey ground, 160 px)
in Cycles (Metal, one serve session) and compares the lit-sphere luminance with the stored Arnold
render: mean ratio, per-channel ratios and block-wise error. The cases are at character scale (mean free
path 0.2-0.6 mm on the 1 cm sphere) and cover the Arnold subsurface types, a skin colour with per-channel
radii, separate diffuse and subsurface colours (subsurface weight 0.5), anisotropy and OpenPBR. Spheres
as translucent as their own size are a known difference (known Arnold differences); there only
the response to anisotropy is checked (RESPONSES).

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_subsurface.py.
The normal run reads that reference without invoking kick.
Constants: SSS_TYPES, OPENPBR_SSS, SSS_ANISOTROPY_SCALE and the SSS_*_CURVE colour curves in
cycles_materials.py.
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
BLOCK = 10            # luminance is compared in 10 x 10 pixel blocks, which averages the walk's noise
# Measured 6 Dec 2026 (character scale, refitted constants): lit-sphere luma 0.976-1.006 of Arnold, per
# channel 0.952-1.031, block-wise relative error 0.015-0.050. The render is repeatable run to run; the
# limits leave room for a Cycles or Metal update.
RATIO_BAND = (0.95, 1.05)
MAX_BLOCK_ERROR = 0.08
CHANNEL_BAND = (0.92, 1.08)

# Character scale: mean free path 0.2-0.6 mm (red) on the 1 cm sweep sphere, where light does not cross
# the object. The grazing distant_70 light shows the red bleed past the shadow terminator.
SKIN, SKIN_RADIUS = [0.9, 0.55, 0.45], [1.0, 0.35, 0.2]
TRANSLUCENT = {"subsurface": 1.0, "subsurfaceScale": 0.5, "subsurfaceColor": [0.8, 0.8, 0.8],
               "subsurfaceRadius": [1.0, 1.0, 1.0]}
CASES = {
    "randomwalk_skin": ("aiStandardSurface", "distant_70",
                        {"subsurface": 1.0, "subsurfaceScale": 0.06, "subsurfaceColor": SKIN,
                         "subsurfaceRadius": SKIN_RADIUS}),
    "randomwalk_grey": ("aiStandardSurface", "dome",
                        {"subsurface": 1.0, "subsurfaceScale": 0.02, "subsurfaceColor": [0.3, 0.3, 0.3],
                         "subsurfaceRadius": [1.0, 1.0, 1.0]}),
    "randomwalk_v2_skin": ("aiStandardSurface", "distant_30",
                           {"subsurface": 1.0, "subsurfaceScale": 0.06, "subsurfaceType": 2,
                            "subsurfaceColor": SKIN, "subsurfaceRadius": SKIN_RADIUS}),
    "diffusion_skin": ("aiStandardSurface", "distant_70",
                       {"subsurface": 1.0, "subsurfaceScale": 0.06, "subsurfaceType": 0,
                        "subsurfaceColor": SKIN, "subsurfaceRadius": SKIN_RADIUS}),
    "separate_colours": ("aiStandardSurface", "distant_30",
                         {"subsurface": 0.5, "subsurfaceScale": 0.06, "baseColor": [0.1, 0.1, 0.1],
                          "subsurfaceColor": SKIN, "subsurfaceRadius": SKIN_RADIUS}),
    "anisotropy": ("aiStandardSurface", "dome",
                   {"subsurface": 1.0, "subsurfaceScale": 0.06, "subsurfaceAnisotropy": 0.6,
                    "subsurfaceColor": SKIN, "subsurfaceRadius": SKIN_RADIUS}),
    "openpbr_skin": ("openPBRSurface", "distant_70",
                     {"subsurfaceWeight": 1.0, "subsurfaceRadius": 0.06, "subsurfaceColor": SKIN,
                      "subsurfaceRadiusScale": SKIN_RADIUS}),
    # Translucent: mean free path half the sphere radius. Cycles is darker than Arnold here at any
    # anisotropy (a known difference), so these two are checked as a response: the lit-mean ratio at
    # g = 0.5 over the ratio at g = 0. Cycles' walk reacts to g about twice as strongly as Arnold's
    # (0.84 with g copied across); cycles_materials scales g by SSS_ANISOTROPY_SCALE.
    "translucent_isotropic": ("aiStandardSurface", "distant_30", TRANSLUCENT),
    "translucent_anisotropy": ("aiStandardSurface", "distant_30", {**TRANSLUCENT, "subsurfaceAnisotropy": 0.5}),
}
# case -> the case its ratio is divided by; both are left out of the absolute bands.
RESPONSES = {"translucent_anisotropy": "translucent_isotropic"}
RESPONSE_BAND = (0.95, 1.05)


def blocks(rgb):
    """10 x 10 pixel block means of the RGB channels, shape (n, n, 3)."""
    rgb = np.asarray(rgb, dtype=np.float64)[..., :3]
    n = SIZE // BLOCK
    return rgb[:n * BLOCK, :n * BLOCK].reshape(n, BLOCK, n, BLOCK, 3).mean(axis=(1, 3))


def interior(table):
    rig = table["rig"]
    n = SIZE // BLOCK
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    x = ((j + 0.5) / n - 0.5) * float(rig["ortho_width"])
    y = (0.5 - (i + 0.5) / n) * float(rig["ortho_width"])
    return x * x + y * y < (float(rig["sphere_radius"]) * 0.85) ** 2


def compare(cycles, reference, inside):
    """(lit-block luma ratio, per-channel ratios, mean block-wise relative error over the channels) of
    Cycles against Arnold. The channels catch a hue shift, such as the red bleed past the terminator."""
    c, k = np.asarray(cycles, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    luma = np.asarray(sweep.REC709_LUMA)
    k_luma, c_luma = k @ luma, c @ luma
    lit = inside & (k_luma > 0.05 * np.percentile(k_luma[inside], 90))
    ratio = float(c_luma[lit].mean() / k_luma[lit].mean())
    channels = tuple(float(c[lit][:, i].mean() / k[lit][:, i].mean()) for i in range(3))
    error = float((np.abs(c[lit] - k[lit]) / np.maximum(k[lit], 0.15 * k[lit].mean(axis=0))).mean())
    return ratio, channels, error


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
    inside = interior(table)
    measured, stored = {}, {}
    session = cycles_preview.CyclesPreviewSession()
    try:
        for name, (node, lighting, attrs) in CASES.items():
            spec = table["nodes"][node]
            merged = {**dict(spec.get("base_attrs") or {}), **attrs}
            case = sweep.SweepCase(case_id=name, node=node, maya_type=spec["maya_type"], category="surface",
                                   rig="sphere", attribute="subsurface", level="check", value=None,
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
    relative = set(RESPONSES) | set(RESPONSES.values())
    ratios = {}
    for name in CASES:
        ratio, channels, error = compare(measured[name], np.asarray(reference[name]), inside)
        ratios[name] = ratio
        rgb = " ".join(f"{value:.3f}" for value in channels)
        if name in relative:
            print(f"     {name}: Cycles/Arnold lit mean {ratio:.3f} (RGB {rgb}), block error {error:.3f}")
            continue
        ok = (RATIO_BAND[0] <= ratio <= RATIO_BAND[1] and error <= MAX_BLOCK_ERROR
              and all(CHANNEL_BAND[0] <= value <= CHANNEL_BAND[1] for value in channels))
        print(f"{'PASS' if ok else 'FAIL'} {name}: Cycles/Arnold lit mean {ratio:.3f} (RGB {rgb}), "
              f"block error {error:.3f}")
        if not ok:
            failures.append(name)
    for name, base in RESPONSES.items():
        response = ratios[name] / ratios[base]
        ok = RESPONSE_BAND[0] <= response <= RESPONSE_BAND[1]
        print(f"{'PASS' if ok else 'FAIL'} {name}: response to anisotropy {response:.3f} of Arnold's "
              f"(ratio {ratios[name]:.3f} over {ratios[base]:.3f})")
        if not ok:
            failures.append(name)
    assert not failures, f"subsurface differs from Arnold: {failures}"
    print("PASS Cycles subsurface matches Arnold on every case")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-subsurface-") as scratch:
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
