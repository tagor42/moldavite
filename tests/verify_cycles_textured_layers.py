"""Coat and sheen mappings with textured inputs in Cycles: against themselves and against Arnold (kick).

The Arnold mappings of cycles_materials (OpenPBR coat darkening, the specular level under the coat, Standard Surface
coat_affect_color / coat_affect_roughness, the sheen colour factor) derive values from the shader's inputs. With a
texture on an input the derived value is built per pixel (see "Coat" and "Sheen" in cycles_materials.py). Sweep-rig
spheres (tests/attribute_sweep.py: orthographic sphere on a grey ground, 160 px) check two things:

1. Internal consistency (no kick): a constant-valued texture (4 x 4 image, Raw) on every textured input of a case renders
   the same as the equal constant attribute: lit-sphere mean ratio 1 +- 0.005, p95 of the per-pixel difference within
   the Metal noise floor (the same case rendered with another sampling seed, --seed of the render command).
2. Against kick: a weight texture with two regions (the northern half of the sphere one value, the southern half the
   other, a 64 x 64 image generated here) must match Arnold's render of it as well as the constant cases do. The
   Cycles / Arnold ratio of every region is compared with the ratio of the constant case with that region's value.

Refresh the reference with SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_textured_layers.py.
The normal run reads that reference without invoking kick.
Textures are generated at run time (numpy, written as 8-bit PNG on the k / 255 grid so that the constant and the
texture hold the same value exactly).
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import zlib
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
# Internal consistency: the constant texture and the constant attribute differ only in the node graph.
CONSISTENCY_MEAN = 0.005
CONSISTENCY_P95_MARGIN = 1.15      # of the noise floor (and never tighter than 0.01: renders agree to 1e-4 and the floor can be 0)
CONSISTENCY_P95_MIN = 0.01
# Against kick: the textured region ratio (Cycles / Arnold) against the constant case's ratio on the same region.
REGION_BAND = 0.04
# The poles and the equator (the texture's edge) are left out of the regions.
LATITUDE_MARGIN = 0.25


def q(value):
    """A value on the 8-bit grid, so that the texture and the constant attribute are the same number."""
    if isinstance(value, (tuple, list)):
        return tuple(q(v) for v in value)
    return round(float(value) * 255.0) / 255.0


def write_png(path: Path, pixels: np.ndarray) -> None:
    """8-bit PNG of a (h, w) grey or (h, w, 3) colour array of values 0-1 (no library needed)."""
    data = np.clip(np.rint(np.asarray(pixels, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
    grey = data.ndim == 2
    height, width = data.shape[:2]
    raw = b"".join(b"\x00" + data[row].tobytes() for row in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 0 if grey else 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6))
                     + chunk(b"IEND", b""))


def image_pixels(spec):
    """The generated image of a texture spec: ("const", value) or ("regions", north, south)."""
    if spec[0] == "const":
        value = np.asarray(q(spec[1]), dtype=np.float64)
        return np.broadcast_to(value, (4, 4, *value.shape)).copy()
    north, south = (np.asarray(q(v), dtype=np.float64) for v in spec[1:])
    image = np.empty((64, 64, *north.shape), dtype=np.float64)
    image[:32] = north           # the first row of an image is the top of the texture: v = 1, the north pole
    image[32:] = south
    return image


CLOTH = {"specular": 0.5, "specularRoughness": 0.5}
# name: (node, lighting, constants, textured, consistency_only)
#   textured: attribute -> (north value, south value), or the constant value of a colour (tuple) with both regions equal
#   consistency_only: attributes that carry a constant-valued texture in the internal check but stay constants in the
#   kick check (a texture of another input of the same derived mapping)
RED = [0.55, 0.08, 0.06]
SCENARIOS = {
    "pbr_coat_red": ("openPBRSurface", "dome",
                     {"baseColor": RED, "coatDarkening": 1.0, "coatRoughness": 0.1, "specularRoughness": 0.4},
                     {"coatWeight": (0.25, 0.75)}, {"baseColor": RED}),
    "pbr_coat_red_metal": ("openPBRSurface", "dome",
                           {"baseColor": RED, "baseMetalness": 0.6, "coatDarkening": 1.0, "coatRoughness": 0.1,
                            "specularRoughness": 0.4},
                           {"coatWeight": (0.25, 0.75)}, {"baseColor": RED}),
    "pbr_metalness_texture": ("openPBRSurface", "dome",
                              {"baseColor": RED, "coatWeight": 0.75, "coatDarkening": 1.0, "coatRoughness": 0.1,
                               "specularRoughness": 0.4},
                              {"baseMetalness": (0.1, 0.7)}, {}),
    "pbr_specular_weight": ("openPBRSurface", "dome",
                            {"baseColor": [0.2, 0.2, 0.2], "coatWeight": 0.5, "coatRoughness": 0.05,
                             "specularRoughness": 0.3},
                            {"specularWeight": (0.3, 1.0)}, {}),
    "std_affect_color": ("aiStandardSurface", "dome",
                         {**CLOTH, "baseColor": [0.6, 0.25, 0.1], "coat": 0.75, "coatRoughness": 0.1},
                         {"coatAffectColor": (0.4, 1.0)}, {"baseColor": [0.6, 0.25, 0.1]}),
    "std_coat_texture": ("aiStandardSurface", "dome",
                         {**CLOTH, "baseColor": [0.6, 0.25, 0.1], "coatAffectColor": 1.0, "coatAffectRoughness": 0.8,
                          "coatRoughness": 0.5},
                         {"coat": (0.25, 0.75)}, {}),
    "std_affect_roughness": ("aiStandardSurface", "dome",
                             {"specular": 0.5, "specularRoughness": 0.2, "baseColor": [0.4, 0.4, 0.4], "coat": 1.0,
                              "coatRoughness": 0.6},
                             {"coatAffectRoughness": (0.3, 1.0)}, {}),
    "std_sheen_metal": ("aiStandardSurface", "dome",
                        {**CLOTH, "baseColor": [0.35, 0.1, 0.1], "metalness": 0.3, "sheenRoughness": 0.7,
                         "sheenColor": [0.5, 0.3, 0.2]},
                        {"sheen": (0.4, 1.0)},
                        {"sheenColor": [0.5, 0.3, 0.2], "sheenRoughness": 0.7, "metalness": 0.3}),
    "pbr_fuzz": ("openPBRSurface", "dome",
                 {"baseColor": [0.5, 0.5, 0.5], "fuzzColor": [0.5, 0.3, 0.2], "fuzzRoughness": 1.0,
                  "specularWeight": 0.0},
                 {"fuzzWeight": (0.4, 1.0)}, {"fuzzColor": [0.5, 0.3, 0.2]}),
}

SCALAR_OUTPUT = "outColorR"
COLOUR_ATTRS = {"baseColor", "sheenColor", "fuzzColor"}


def variant_specs(name):
    """{variant: (attributes, {attribute: texture spec})} of a scenario."""
    node, lighting, constants, textured, extra = SCENARIOS[name]
    north = {attr: q(values[0]) for attr, values in textured.items()}
    south = {attr: q(values[1]) for attr, values in textured.items()}
    constants = {attr: q(value) if not isinstance(value, list) else list(q(value)) for attr, value in constants.items()}
    extra_attrs = {attr: list(q(value)) if isinstance(value, list) else q(value) for attr, value in extra.items()}
    fixed = {attr: spec for attr, spec in constants.items() if attr not in extra_attrs}
    return {
        "const_n": ({**constants, **north}, {}),
        "const_s": ({**constants, **south}, {}),
        "const_n_seed": ({**constants, **north}, {}),
        "tex_n": ({**fixed},
                  {**{attr: ("const", value) for attr, value in north.items()},
                   **{attr: ("const", value) for attr, value in extra_attrs.items()}}),
        "regions": ({**constants}, {attr: ("regions", q(values[0]), q(values[1])) for attr, values in textured.items()}),
    }


def build_variant(cmds, silica_maya, table, name, variant, root: Path):
    node, lighting, *_ = SCENARIOS[name]
    attrs, textures = variant_specs(name)[variant]
    spec = table["nodes"][node]
    merged = {**dict(spec.get("base_attrs") or {}), **attrs}
    case = sweep.SweepCase(case_id=f"{name}_{variant}", node=node, maya_type=spec["maya_type"], category="surface",
                           rig="sphere", attribute="textured", level="check", value=None, lighting=lighting,
                           attrs=merged)
    dome_hdr, ies = root / "sweep_dome.hdr", root / "sweep_fixture.ies"
    cam, cam_shape, missing = sweep._build_case_scene(cmds, silica_maya, case, table, dome_hdr=dome_hdr,
                                                      ies_file=ies, vdb_dir=None)
    assert not missing, (name, variant, missing)
    for attr, texture in textures.items():
        image = root / f"{name}_{variant}_{attr}.png"
        write_png(image, image_pixels(texture))
        file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"{attr}File")
        cmds.setAttr(f"{file_node}.fileTextureName", str(image), type="string")
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
        cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
        cmds.setAttr(f"{file_node}.filterType", 0)      # no mip-mapping: the texture is read as it is
        plug = f"{file_node}.outColor" if attr in COLOUR_ATTRS else f"{file_node}.{SCALAR_OUTPUT}"
        cmds.connectAttr(plug, f"SweepMat.{attr}", force=True)
    return cam, cam_shape


def blocks(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)[..., :3]
    n = SIZE // BLOCK
    return rgb[:n * BLOCK, :n * BLOCK].reshape(n, BLOCK, n, BLOCK, 3).mean(axis=(1, 3))


def sphere_coordinates(table, count):
    """(radius, latitude) of every cell centre of a count x count grid over the image, in sphere radii: the latitude
    is the world height of the visible sphere point (the camera looks down by camera_tilt_deg)."""
    rig = table["rig"]
    j, i = np.meshgrid(np.arange(count), np.arange(count))
    x = ((j + 0.5) / count - 0.5) * float(rig["ortho_width"]) / float(rig["sphere_radius"])
    y = (0.5 - (i + 0.5) / count) * float(rig["ortho_width"]) / float(rig["sphere_radius"])
    radius = np.sqrt(x * x + y * y)
    z = np.sqrt(np.maximum(1.0 - radius * radius, 0.0))
    tilt = math.radians(abs(float(rig["camera_tilt_deg"])))
    return radius, y * math.cos(tilt) + z * math.sin(tilt)


def luma(rgb):
    return np.asarray(rgb, dtype=np.float64)[..., :3] @ np.asarray(sweep.REC709_LUMA)


def internal_consistency(const, texture, floor, radius):
    """(mean ratio, p95 of the per-pixel relative difference, p95 noise floor) over the lit sphere (full resolution)."""
    inside = radius < 0.85
    a, b, c = luma(const), luma(texture), luma(floor)
    scale = a[inside].mean()
    ratio = float(b[inside].mean() / scale)
    return (ratio, float(np.percentile(np.abs(b - a)[inside] / scale, 95)),
            float(np.percentile(np.abs(c - a)[inside] / scale, 95)))


def region_ratio(cycles, kick, mask):
    return float(luma(cycles)[mask].sum() / luma(kick)[mask].sum())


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
    mtoa_version = str(cmds.pluginInfo("mtoa", q=True, version=True) or "unknown")
    names = [n for n in SCENARIOS if not args.only or n in args.only]
    cycles, stored = {}, {}
    session = cycles_preview.CyclesPreviewSession()
    try:
        for name in names:
            for variant in variant_specs(name):
                case_dir = root / f"{name}_{variant}"
                case_dir.mkdir(exist_ok=True)
                cam, cam_shape = build_variant(cmds, silica_maya, table, name, variant, root)
                if refresh and variant in ("const_n", "const_s", "regions"):
                    kick_rgb, *_ = sweep._render_kick_case(
                        cmds, cam_shape, case_dir, arnold_reference, pipeline, size=SIZE, aa=ARNOLD_AA, kick=args.kick,
                        mtoa_version=mtoa_version, cache_dir=None, asset_hashes=asset_hashes, oiiotool=oiiotool,
                        is_volume=False, keep_exr=False)
                    stored[f"{name}/{variant}"] = blocks(kick_rgb).tolist()
                seed = sweep.DEFAULT_SEED
                if variant == "const_n_seed":      # the noise floor: the same case, another sampling pattern
                    sweep.DEFAULT_SEED = seed + 1
                try:
                    rgb, _, _, warnings, _ = sweep._render_cycles_case(
                        cmds, session, install, cycles_render, pipeline, cam, case_dir, size=SIZE, spp=SPP,
                        device="METAL", oiiotool=oiiotool, keep_exr=False, keep_usd=False)
                finally:
                    sweep.DEFAULT_SEED = seed
                assert not warnings.get("materials"), (name, variant, warnings)
                cycles[f"{name}/{variant}"] = rgb
    finally:
        session.close()

    if refresh:
        if args.only:      # a partial refresh keeps the other scenarios' references
            stored = {**arnold_reference._read().get(REFERENCE, {}).get("cases", {}), **stored}
        meta = arnold_reference.refresh_metadata(REFERENCE, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, stored, {**meta, "size": SIZE, "aa": ARNOLD_AA, "block": BLOCK})
        print(f"Stored Arnold reference for {sorted(stored)}")
        reference = stored
    else:
        needed = [f"{n}/{v}" for n in names for v in ("const_n", "const_s", "regions")]
        reference = arnold_reference.load(REFERENCE, required_cases=needed)

    full_radius, _ = sphere_coordinates(table, SIZE)
    n = SIZE // BLOCK
    block_radius, block_latitude = sphere_coordinates(table, n)
    north = (block_radius < 0.8) & (block_latitude > LATITUDE_MARGIN)
    south = (block_radius < 0.8) & (block_latitude < -LATITUDE_MARGIN)
    failures = []
    print("Internal consistency (constant-valued texture against the constant attribute)")
    for name in names:
        ratio, p95, floor = internal_consistency(cycles[f"{name}/const_n"], cycles[f"{name}/tex_n"],
                                                 cycles[f"{name}/const_n_seed"], full_radius)
        ok = abs(ratio - 1.0) <= CONSISTENCY_MEAN and p95 <= max(floor * CONSISTENCY_P95_MARGIN, CONSISTENCY_P95_MIN)
        print(f"{'PASS' if ok else 'FAIL'} {name}: texture / constant mean {ratio:.4f}, p95 {p95:.4f} "
              f"(noise floor {floor:.4f})")
        if not ok:
            failures.append(f"{name} consistency")
    print("Against kick (Cycles / Arnold per region; the region ratio of the textured sphere against the constants)")
    for name in names:
        kick = {v: np.asarray(reference[f"{name}/{v}"]) for v in ("const_n", "const_s", "regions")}
        cyc = {v: blocks(cycles[f"{name}/{v}"]) for v in kick}
        parts = []
        ok = True
        for label, mask, constant in (("north", north, "const_n"), ("south", south, "const_s")):
            lit = mask & (luma(kick[constant]) > 0.0)
            texture_ratio = region_ratio(cyc["regions"], kick["regions"], lit)
            constant_ratio = region_ratio(cyc[constant], kick[constant], lit)
            parts.append(f"{label} {texture_ratio:.3f} (constant {constant_ratio:.3f})")
            ok = ok and abs(texture_ratio - constant_ratio) <= REGION_BAND
        print(f"{'PASS' if ok else 'FAIL'} {name}: " + ", ".join(parts))
        if not ok:
            failures.append(f"{name} regions")
    assert not failures, f"textured inputs differ: {failures}"
    print("PASS textured coat and sheen inputs match the constants and Arnold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--only", nargs="*", default=[], help="scenario names (default: all)")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with TemporaryDirectory(prefix="silica-texlayers-") as scratch:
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
