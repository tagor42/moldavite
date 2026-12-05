"""Verify cycles_textures.image_alpha_class against Maya's real file.fileHasAlpha (mayapy).

Builds a corpus of stdlib-generated images (all PNG colour types/depths/tRNS, TIFF/BigTIFF,
EXR headers, TGA, BMP, JPEG/HDR magic, wrong extensions, truncated/empty/missing, UDIM) plus
real images written with Moldavite's oiiotool (RGB, RGBA, grey, 8- and 16-bit PNG, TIFF and EXR).

Creates one Maya file node per image and compares cmds.getAttr("<node>.fileHasAlpha") with
cycles_textures.image_alpha_class:
- Fails on any case where image_alpha_class == "none" and Maya reports fileHasAlpha == True.
- Reports (without failing) where image_alpha_class == "alpha" agrees or disagrees with Maya,
  as evidence for a later phase.

  mayapy tests/verify_file_alpha.py [--keep DIR] [--oiiotool PATH]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import silica_pipeline as pipeline  # noqa: E402
from test_file_alpha import (  # noqa: E402
    make_bmp,
    make_exr_header,
    make_hdr_magic,
    make_jpeg_magic,
    make_png,
    make_tga,
    make_tiff,
)


def _write_generated_corpus(root: Path) -> list[tuple[str, Path, bool]]:
    """Write stdlib-generated images. Returns list of (label, maya_path, is_udim)."""
    gen = root / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    cases: list[tuple[str, Path, bool]] = []

    def add(label: str, filename: str, data: bytes) -> None:
        path = gen / filename
        path.write_bytes(data)
        cases.append((label, path, False))

    # PNG: every colour type (0, 2, 3, 4, 6), with/without tRNS, 8- and 16-bit.
    for color_type, tag in ((0, "grey"), (2, "rgb"), (3, "pal"), (4, "ga"), (6, "rgba")):
        depths = (8,) if color_type == 3 else (8, 16)
        trns_opts = (False, True) if color_type in (0, 2, 3) else (False,)
        for depth in depths:
            for trns in trns_opts:
                suffix = "_trns" if trns else ""
                name = f"png_{tag}_{depth}b{suffix}"
                add(name, f"{name}.png", make_png(color_type, depth, trns=trns))

    # TIFF and BigTIFF
    add("tiff_rgb", "tiff_rgb.tif", make_tiff(2, 3))
    add("tiff_rgba_unassoc", "tiff_rgba_unassoc.tif", make_tiff(2, 4, extra=(2,)))
    add("tiff_rgba_assoc", "tiff_rgba_assoc.tif", make_tiff(2, 4, extra=(1,)))
    add("tiff_grey", "tiff_grey.tif", make_tiff(1, 1))
    add("tiff_grey_extra0", "tiff_grey_extra0.tif", make_tiff(1, 2, extra=(0,)))
    add("tiff_cmyk", "tiff_cmyk.tif", make_tiff(5, 4))
    add("bigtiff_rgb", "bigtiff_rgb.tx", make_tiff(2, 3, big=True))
    add("bigtiff_rgba", "bigtiff_rgba.tx", make_tiff(2, 4, extra=(2,), big=True))

    # Minimal EXR headers
    add("exr_hdr_rgb", "exr_hdr_rgb.exr", make_exr_header(("R", "G", "B")))
    add("exr_hdr_rgba", "exr_hdr_rgba.exr", make_exr_header(("R", "G", "B", "A")))
    add("exr_hdr_y", "exr_hdr_y.exr", make_exr_header(("Y",)))
    add("exr_hdr_layered_a", "exr_hdr_layered_a.exr", make_exr_header(("diffuse.A",)))

    # TGA
    add("tga_24", "tga_24.tga", make_tga(2, 24))
    add("tga_24_rle", "tga_24_rle.tga", make_tga(10, 24))
    add("tga_8_grey", "tga_8_grey.tga", make_tga(3, 8))
    add("tga_32", "tga_32.tga", make_tga(2, 32, descriptor=0x08))

    # BMP
    add("bmp_24", "bmp_24.bmp", make_bmp(24))
    add("bmp_32", "bmp_32.bmp", make_bmp(32))

    # JPEG and HDR magic
    add("jpeg_magic", "jpeg_magic.jpg", make_jpeg_magic())
    add("hdr_radiance", "hdr_radiance.hdr", make_hdr_magic(b"#?RADIANCE"))
    add("hdr_rgbe", "hdr_rgbe.hdr", make_hdr_magic(b"#?RGBE"))

    # Wrong extension, truncated, zero-byte, missing
    add("wrong_ext_png_rgba_as_jpg", "rgba_as.jpg", make_png(6))
    add("wrong_ext_png_rgb_as_jpg", "rgb_as.jpg", make_png(2))
    add("truncated_png", "truncated.png", make_png(2)[:20])
    add("zero_byte", "empty.png", b"")
    cases.append(("missing_file", gen / "missing.png", False))

    # UDIM sets: one all-RGB ("none") and one with an alpha tile ("alpha")
    udim_rgb_1 = gen / "udim_rgb.1001.png"
    udim_rgb_2 = gen / "udim_rgb.1002.png"
    udim_rgb_1.write_bytes(make_png(2))
    udim_rgb_2.write_bytes(make_png(2))
    cases.append(("udim_all_rgb", udim_rgb_1, True))

    udim_mix_1 = gen / "udim_mix.1001.png"
    udim_mix_2 = gen / "udim_mix.1002.png"
    udim_mix_1.write_bytes(make_png(2))
    udim_mix_2.write_bytes(make_png(6))
    cases.append(("udim_one_alpha", udim_mix_1, True))

    return cases


def _write_oiiotool_corpus(root: Path, oiiotool: str) -> list[tuple[str, Path, bool]]:
    """Write real RGB, RGBA, grey and 16-bit PNG, TIFF and EXR images with oiiotool."""
    real = root / "oiiotool"
    real.mkdir(parents=True, exist_ok=True)
    cases: list[tuple[str, Path, bool]] = []

    def run(label: str, filename: str, *args: str) -> None:
        out = real / filename
        subprocess.run([oiiotool, *args, "-o", str(out)], check=True, capture_output=True)
        cases.append((label, out, False))

    # PNG: 8-bit and 16-bit RGB, RGBA, grey
    for depth, tag in (("uint8", "8b"), ("uint16", "16b")):
        run(f"oiio_png_rgb_{tag}", f"png_rgb_{tag}.png",
            "--pattern", "constant:color=0.2,0.5,0.8", "8x8", "3", "-d", depth)
        run(f"oiio_png_rgba_{tag}", f"png_rgba_{tag}.png",
            "--pattern", "constant:color=0.2,0.5,0.8,0.5", "8x8", "4", "-d", depth)
        run(f"oiio_png_grey_{tag}", f"png_grey_{tag}.png",
            "--pattern", "constant:color=0.5", "8x8", "1", "-d", depth)

    # TIFF: 8-bit and 16-bit RGB, RGBA, grey
    for depth, tag in (("uint8", "8b"), ("uint16", "16b")):
        run(f"oiio_tif_rgb_{tag}", f"tif_rgb_{tag}.tif",
            "--pattern", "constant:color=0.2,0.5,0.8", "8x8", "3", "-d", depth)
        run(f"oiio_tif_rgba_{tag}", f"tif_rgba_{tag}.tif",
            "--pattern", "constant:color=0.2,0.5,0.8,0.5", "8x8", "4", "-d", depth)
        run(f"oiio_tif_grey_{tag}", f"tif_grey_{tag}.tif",
            "--pattern", "constant:color=0.5", "8x8", "1", "-d", depth)

    # EXR: 16-bit half and 32-bit float RGB, RGBA, grey (Y)
    for depth, tag in (("half", "16b"), ("float", "32b")):
        run(f"oiio_exr_rgb_{tag}", f"exr_rgb_{tag}.exr",
            "--pattern", "constant:color=0.2,0.5,0.8", "8x8", "3", "-d", depth)
        run(f"oiio_exr_rgba_{tag}", f"exr_rgba_{tag}.exr",
            "--pattern", "constant:color=0.2,0.5,0.8,0.5", "8x8", "4", "-d", depth)
        run(f"oiio_exr_grey_{tag}", f"exr_grey_{tag}.exr",
            "--pattern", "constant:color=0.5", "8x8", "1", "--chnames", "Y", "-d", depth)

    # Real JPEG and HDR via oiiotool
    run("oiio_jpg_rgb", "jpg_rgb.jpg",
        "--pattern", "constant:color=0.2,0.5,0.8", "8x8", "3", "-d", "uint8")
    run("oiio_hdr_rgb", "hdr_rgb.hdr",
        "--pattern", "constant:color=0.2,0.5,0.8", "8x8", "3", "-d", "float")

    return cases


def verify(root: Path, oiiotool: str | None) -> None:
    from maya import cmds
    import cycles_textures as textures

    cmds.file(new=True, force=True)
    cases = _write_generated_corpus(root)
    if oiiotool:
        cases.extend(_write_oiiotool_corpus(root, oiiotool))
    else:
        print("[verify_file_alpha] WARNING: oiiotool not found; running stdlib corpus only")

    counts = {"none": 0, "alpha": 0, "unknown": 0}
    alpha_agree = 0
    alpha_disagree: list[tuple[str, str, bool]] = []
    failures: list[tuple[str, str, str, bool]] = []

    for index, (label, maya_path, is_udim) in enumerate(cases):
        node = cmds.createNode("file", name=f"alphaCheck_{index}", skipSelect=True)
        if is_udim:
            cmds.setAttr(f"{node}.uvTilingMode", 3)
        cmds.setAttr(f"{node}.fileTextureName", str(maya_path), type="string")

        resolved = textures.udim_template(str(maya_path), 3) if is_udim else str(maya_path)
        header_class = textures.image_alpha_class(resolved)
        maya_has_alpha = bool(cmds.getAttr(f"{node}.fileHasAlpha"))
        counts[header_class] += 1

        if header_class == "none" and maya_has_alpha:
            failures.append((label, resolved, header_class, maya_has_alpha))
        elif header_class == "alpha":
            if maya_has_alpha:
                alpha_agree += 1
            else:
                alpha_disagree.append((label, resolved, maya_has_alpha))

    if alpha_disagree:
        print("[verify_file_alpha] alpha-class disagreements (non-fatal, Phase B evidence):")
        for label, path, maya_val in alpha_disagree:
            print(f"  {label}: header=alpha maya={maya_val} ({path})")

    if failures:
        lines = [f"  {label}: header={cls} maya={val} ({path})" for label, path, cls, val in failures]
        raise AssertionError("FAIL verify_file_alpha (header='none' but Maya reported True):\n" + "\n".join(lines))

    total = len(cases)
    print(
        f"PASS verify_file_alpha: total={total} "
        f"none={counts['none']} alpha={counts['alpha']} unknown={counts['unknown']} "
        f"alpha_agree={alpha_agree} alpha_disagree={len(alpha_disagree)} failures=0"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify image_alpha_class against Maya file.fileHasAlpha.")
    parser.add_argument("--keep", type=Path, default=None, help="Keep generated corpus images in this folder.")
    parser.add_argument("--oiiotool", type=str, default=None, help="Path to oiiotool executable.")
    args = parser.parse_args([a for a in sys.argv[1:] if not a.endswith('.py')])  # run-all-tests passes the script path

    oiiotool = args.oiiotool or pipeline.find_tool(
        "oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"],
    )

    import maya.standalone

    if args.keep is not None:
        args.keep.mkdir(parents=True, exist_ok=True)
        scratch_ctx = None
        root = args.keep.resolve()
    else:
        scratch_ctx = tempfile.TemporaryDirectory(prefix=".verify-file-alpha-", dir=PROJECT)
        root = Path(scratch_ctx.name).resolve()

    try:
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(root, oiiotool)
        finally:
            maya.standalone.uninitialize()
    finally:
        if scratch_ctx is not None:
            scratch_ctx.cleanup()


if __name__ == "__main__":
    main()
