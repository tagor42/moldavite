"""Pure-Python unit tests for cycles_textures.image_alpha_class, file_has_alpha, disk memo and UDIM batching."""

from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
import threading
import unittest
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
sys.path.insert(0, str(PROJECT / "tests"))

import cycles_materials as cm  # noqa: E402
import cycles_textures as textures  # noqa: E402
import silica_materials_convert as convert  # noqa: E402
from test_cycles_material_warnings import Graph, fake_resolver, load_resolver  # noqa: E402


# ---------------------------------------------------------------------------
# Stdlib-only minimal image builders (reused by tests/verify_file_alpha.py)
# ---------------------------------------------------------------------------

def make_png(color_type: int, bit_depth: int = 8, *, trns: bool = False, width: int = 2, height: int = 2) -> bytes:
    """Build a valid minimal PNG for any colour type (0, 2, 3, 4, 6), 8- or 16-bit, with optional tRNS."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    sample_bytes = bit_depth // 8
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    parts = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", ihdr)]
    if color_type == 3:
        parts.append(chunk(b"PLTE", bytes((32, 96, 192, 220, 40, 20))))
    if trns:
        if color_type == 0:
            parts.append(chunk(b"tRNS", struct.pack(">H", 0)))
        elif color_type == 2:
            parts.append(chunk(b"tRNS", struct.pack(">3H", 0, 0, 0)))
        elif color_type == 3:
            parts.append(chunk(b"tRNS", bytes((128, 255))))
    if color_type == 3:
        pixel = b"\x00"
    elif bit_depth == 8:
        pixel = bytes((64, 128, 192, 128)[:channels])
    else:
        pixel = struct.pack(f">{channels}H", *(16384, 32768, 49152, 32768)[:channels])
    assert len(pixel) == channels * sample_bytes
    raw_rows = b"".join(b"\x00" + pixel * width for _ in range(height))
    parts.append(chunk(b"IDAT", zlib.compress(raw_rows)))
    parts.append(chunk(b"IEND", b""))
    return b"".join(parts)


def make_tiff(
    photometric: int,
    samples: int,
    *,
    extra: tuple[int, ...] = (),
    endian: str = "<",
    big: bool = False,
    omit_samples_tag: bool = False,
    width: int = 2,
    height: int = 2,
) -> bytes:
    """Build a valid uncompressed 8-bit classic TIFF or BigTIFF with a single IFD."""
    order = b"II" if endian == "<" else b"MM"
    pixels = bytes((64, 128, 192, 128, 255)[:samples]) * (width * height)
    inline_shorts = 4 if big else 2

    # Tag tuples: (tag_id, field_type, values_tuple)
    # Types: 3=SHORT, 4=LONG, 16=LONG8
    long_type = 16 if big else 4
    entries = [
        (256, 3, (width,)),
        (257, 3, (height,)),
        (258, 3, (8,) * samples),
        (259, 3, (1,)),
        (262, 3, (photometric,)),
        (273, long_type, (0,)),  # placeholder for StripOffsets
    ]
    if not omit_samples_tag:
        entries.append((277, 3, (samples,)))
    entries.append((278, 3, (height,)))
    entries.append((279, long_type, (len(pixels),)))
    if extra:
        entries.append((338, 3, extra))
    entries.sort(key=lambda item: item[0])

    header_size = 16 if big else 8
    entry_size = 20 if big else 12
    count_size = 8 if big else 2
    next_ifd_size = 8 if big else 4
    ifd_offset = header_size
    extra_data_offset = ifd_offset + count_size + len(entries) * entry_size + next_ifd_size

    out_of_line = bytearray()
    packed_entries = []
    # Reserve out-of-line data for non-strip tags first so we know exact pixel offset.
    encoded = []
    for tag, kind, values in entries:
        if tag == 273:
            encoded.append((tag, kind, values, None))
            continue
        if kind == 3 and len(values) > inline_shorts:
            offset = extra_data_offset + len(out_of_line)
            out_of_line.extend(struct.pack(f"{endian}{len(values)}H", *values))
            encoded.append((tag, kind, values, offset))
        else:
            encoded.append((tag, kind, values, None))

    pixel_offset = extra_data_offset + len(out_of_line)
    val_size = 8 if big else 4
    for tag, kind, values, ext_offset in encoded:
        if tag == 273:
            values = (pixel_offset,)
        if ext_offset is not None:
            raw_val = struct.pack(endian + ("Q" if big else "I"), ext_offset)
        elif kind == 3:
            raw_val = struct.pack(f"{endian}{len(values)}H", *values).ljust(val_size, b"\x00")
        elif kind == 4:
            raw_val = struct.pack(endian + "I", values[0]).ljust(val_size, b"\x00")
        else:
            raw_val = struct.pack(endian + "Q", values[0])
        if big:
            packed_entries.append(struct.pack(endian + "HHQ", tag, kind, len(values)) + raw_val)
        else:
            packed_entries.append(struct.pack(endian + "HHI", tag, kind, len(values)) + raw_val)

    if big:
        header = order + struct.pack(endian + "HHHQ", 43, 8, 0, ifd_offset)
        ifd = struct.pack(endian + "Q", len(packed_entries)) + b"".join(packed_entries) + struct.pack(endian + "Q", 0)
    else:
        header = order + struct.pack(endian + "HI", 42, ifd_offset)
        ifd = struct.pack(endian + "H", len(packed_entries)) + b"".join(packed_entries) + struct.pack(endian + "I", 0)
    return header + ifd + bytes(out_of_line) + pixels


def make_exr_header(channels: tuple[str, ...], *, flags: int = 0, pixel_type: int = 1) -> bytes:
    """Build a minimal OpenEXR header with the given channel names (sorted as EXR requires)."""
    def attr(name: bytes, kind: bytes, payload: bytes) -> bytes:
        return name + b"\x00" + kind + b"\x00" + struct.pack("<i", len(payload)) + payload

    chlist = bytearray()
    for ch in sorted(channels):
        chlist.extend(ch.encode("ascii") + b"\x00")
        chlist.extend(struct.pack("<iBBBBii", pixel_type, 0, 0, 0, 0, 1, 1))
    chlist.append(0)

    box = struct.pack("<iiii", 0, 0, 1, 1)
    header = bytearray()
    header.extend(b"\x76\x2f\x31\x01")
    header.extend(struct.pack("<I", 2 | flags))
    header.extend(attr(b"channels", b"chlist", bytes(chlist)))
    header.extend(attr(b"compression", b"compression", b"\x00"))
    header.extend(attr(b"dataWindow", b"box2i", box))
    header.extend(attr(b"displayWindow", b"box2i", box))
    header.extend(attr(b"lineOrder", b"lineOrder", b"\x00"))
    header.extend(attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1.0)))
    header.extend(attr(b"screenWindowCenter", b"v2f", struct.pack("<ff", 0.0, 0.0)))
    header.extend(attr(b"screenWindowWidth", b"float", struct.pack("<f", 1.0)))
    header.append(0)
    return bytes(header)


def make_tga(
    image_type: int,
    bits: int,
    *,
    descriptor: int = 0,
    footer: bool = False,
    width: int = 2,
    height: int = 2,
) -> bytes:
    """Build a valid minimal TGA image (uncompressed types 2/3 or RLE types 10/11)."""
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, image_type, 0, 0, 0, 0, 0, width, height, bits, descriptor)
    stride = bits // 8
    pixel = bytes((64, 128, 192, 128)[:stride])
    if image_type in (10, 11):
        # Single RLE run packet covering width * height pixels (must be <= 128).
        pixels = bytes((0x80 | (width * height - 1),)) + pixel
    else:
        pixels = pixel * (width * height)
    tail = struct.pack("<II18s", 0, 0, b"TRUEVISION-XFILE.\0") if footer else b""
    return header + pixels + tail


def make_bmp(bpp: int, *, width: int = 2, height: int = 2, dib_size: int = 40,
             compression: int = 0, alpha_mask: int = 0) -> bytes:
    """Build a valid minimal BMP image (BITMAPINFOHEADER or BITMAPV3/V4)."""
    row_raw = ((width * bpp + 7) // 8)
    row_stride = (row_raw + 3) & ~3
    pixels = bytes([0x80] * (row_stride * height))
    pixel_offset = 14 + dib_size
    file_size = pixel_offset + len(pixels)
    file_hdr = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, pixel_offset)
    dib = bytearray(struct.pack("<IiiHHIIIIII", dib_size, width, height, 1, bpp, compression,
                                len(pixels), 2835, 2835, 0, 0))
    if dib_size > 40:
        dib.extend(b"\x00" * (dib_size - 40))
        if dib_size >= 56 and compression == 3:
            struct.pack_into("<IIII", dib, 40, 0x0f00, 0x00f0, 0x000f, alpha_mask)
    return file_hdr + bytes(dib) + pixels


def make_jpeg_magic() -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def make_hdr_magic(signature: bytes = b"#?RADIANCE") -> bytes:
    return signature + b"\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x80"


class CountingCmds:
    """Minimal Maya cmds stub that counts fileHasAlpha getAttr calls."""

    def __init__(self, *, maya_version: str = "2027"):
        self.maya_version = maya_version
        self.attrs: dict[str, object] = {}
        self.has_alpha_calls: list[str] = []

    def about(self, version: bool = False):
        if version:
            return self.maya_version
        return None

    def attributeQuery(self, attr: str, node: str, exists: bool = True) -> bool:
        return f"{node}.{attr}" in self.attrs

    def getAttr(self, plug: str):
        if plug.endswith(".fileHasAlpha"):
            self.has_alpha_calls.append(plug)
        return self.attrs[plug]


class ImageAlphaClassTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        textures._read_image_alpha_class.cache_clear()

    def write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_png_all_color_types_depths_and_trns(self):
        cases = (
            ("g8.png", 0, 8, False, "none"),
            ("g8_trns.png", 0, 8, True, "unknown"),
            ("g16.png", 0, 16, False, "none"),
            ("g16_trns.png", 0, 16, True, "unknown"),
            ("rgb8.png", 2, 8, False, "none"),
            ("rgb8_trns.png", 2, 8, True, "unknown"),
            ("rgb16.png", 2, 16, False, "none"),
            ("rgb16_trns.png", 2, 16, True, "unknown"),
            ("pal8.png", 3, 8, False, "none"),
            ("pal8_trns.png", 3, 8, True, "unknown"),
            ("ga8.png", 4, 8, False, "alpha"),
            ("ga16.png", 4, 16, False, "alpha"),
            ("rgba8.png", 6, 8, False, "alpha"),
            ("rgba16.png", 6, 16, False, "alpha"),
        )
        for name, color_type, bit_depth, trns, expected in cases:
            with self.subTest(name=name):
                path = self.write(name, make_png(color_type, bit_depth, trns=trns))
                self.assertEqual(textures.image_alpha_class(path), expected)

    def test_tiff_and_bigtiff(self):
        for endian, suffix in (("<", "le"), (">", "be")):
            cases = (
                (f"rgb_{suffix}.tif", 2, 3, (), False, False, "none"),
                (f"rgba_unassoc_{suffix}.tif", 2, 4, (2,), False, False, "alpha"),
                (f"rgba_assoc_{suffix}.tif", 2, 4, (1,), False, False, "alpha"),
                (f"grey_{suffix}.tif", 1, 1, (), False, False, "none"),
                (f"grey_omit_spp_{suffix}.tif", 1, 1, (), False, True, "none"),
                (f"grey_extra0_{suffix}.tif", 1, 2, (0,), False, False, "unknown"),
                (f"cmyk_{suffix}.tif", 5, 4, (), False, False, "none"),
                (f"ycbcr_{suffix}.tif", 6, 3, (), False, False, "none"),
                (f"rgb4_no_extra_{suffix}.tif", 2, 4, (), False, False, "unknown"),
                (f"big_rgb_{suffix}.tx", 2, 3, (), True, False, "none"),
                (f"big_rgba_{suffix}.tx", 2, 4, (2,), True, False, "alpha"),
                (f"big_cmyk_{suffix}.tif", 5, 4, (), True, False, "none"),
            )
            for name, photo, samples, extra, big, omit_spp, expected in cases:
                with self.subTest(name=name):
                    path = self.write(name, make_tiff(photo, samples, extra=extra, endian=endian,
                                                      big=big, omit_samples_tag=omit_spp))
                    self.assertEqual(textures.image_alpha_class(path), expected)

    def test_exr_headers(self):
        cases = (
            ("rgb.exr", ("R", "G", "B"), 0, "none"),
            ("rgba.exr", ("R", "G", "B", "A"), 0, "alpha"),
            ("y.exr", ("Y",), 0, "none"),
            ("yryby.exr", ("Y", "RY", "BY"), 0, "none"),
            ("tiled_rgb.exr", ("R", "G", "B"), 0x0200, "none"),
            ("longnames_rgba.exr", ("R", "G", "B", "A"), 0x0400, "alpha"),
            ("layered_a_only.exr", ("diffuse.A",), 0, "unknown"),
            ("layered_rgba.exr", ("diffuse.R", "diffuse.G", "diffuse.B", "diffuse.A"), 0, "unknown"),
            ("rgb_plus_layered_a.exr", ("R", "G", "B", "diffuse.A"), 0, "unknown"),
            ("multipart_rgb.exr", ("R", "G", "B"), 0x1000, "unknown"),
            ("deep_rgb.exr", ("R", "G", "B"), 0x0800, "unknown"),
        )
        for name, channels, flags, expected in cases:
            with self.subTest(name=name):
                path = self.write(name, make_exr_header(channels, flags=flags))
                self.assertEqual(textures.image_alpha_class(path), expected)

    def test_tga_and_bmp(self):
        tga_cases = (
            ("rgb24.tga", 2, 24, 0, False, "none"),
            ("rgb24_rle.tga", 10, 24, 0, False, "none"),
            ("grey8.tga", 3, 8, 0, False, "none"),
            ("grey8_rle.tga", 11, 8, 0, False, "none"),
            ("rgba32.tga", 2, 32, 0x08, False, "unknown"),
            ("ga16.tga", 3, 16, 0x08, False, "unknown"),
            ("rgb16.tga", 2, 16, 0, False, "unknown"),
            ("footer_rgb24.dat", 2, 24, 0, True, "none"),
        )
        for name, img_type, bits, desc, footer, expected in tga_cases:
            with self.subTest(name=name):
                path = self.write(name, make_tga(img_type, bits, descriptor=desc, footer=footer))
                self.assertEqual(textures.image_alpha_class(path), expected)

        bmp_cases = (
            ("rgb24.bmp", 24, 40, 0, 0, "none"),
            ("rgba32.bmp", 32, 40, 0, 0, "unknown"),
            ("idx8.bmp", 8, 40, 0, 0, "none"),
            ("rgb16_v3_no_alpha.bmp", 16, 56, 3, 0, "none"),
            ("argb16_v3_alpha.bmp", 16, 56, 3, 0xf000, "unknown"),
        )
        for name, bpp, dib_size, comp, alpha_mask, expected in bmp_cases:
            with self.subTest(name=name):
                path = self.write(name, make_bmp(bpp, dib_size=dib_size, compression=comp, alpha_mask=alpha_mask))
                self.assertEqual(textures.image_alpha_class(path), expected)

    def test_jpeg_and_hdr_magic(self):
        self.assertEqual(textures.image_alpha_class(self.write("photo.jpg", make_jpeg_magic())), "none")
        self.assertEqual(textures.image_alpha_class(self.write("sky.hdr", make_hdr_magic(b"#?RADIANCE"))), "none")
        self.assertEqual(textures.image_alpha_class(self.write("sky2.hdr", make_hdr_magic(b"#?RGBE"))), "none")

    def test_wrong_extension_and_invalid_files(self):
        # PNG bytes named .jpg must be classified from PNG magic, not extension.
        self.assertEqual(textures.image_alpha_class(self.write("rgba_as.jpg", make_png(6))), "alpha")
        self.assertEqual(textures.image_alpha_class(self.write("rgb_as.jpg", make_png(2))), "none")
        # Unknown formats
        self.assertEqual(textures.image_alpha_class(self.write("doc.psd", b"8BPS" + bytes(32))), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("pic.webp", b"RIFF\x10\x00\x00\x00WEBPVP8 ")), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("anim.gif", b"GIF89a" + bytes(16))), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("maya.iff", b"FOR4" + bytes(16))), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("tex.dds", b"DDS " + bytes(16))), "unknown")
        # Truncated, zero-byte, and missing files
        self.assertEqual(textures.image_alpha_class(self.write("trunc_png.png", make_png(2)[:20])), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("trunc_png_no_idat.png", make_png(2)[:33])), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("trunc_exr.exr", make_exr_header(("R", "G", "B"))[:16])), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("trunc_tif.tif", make_tiff(2, 3)[:10])), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("trunc_tga.tga", make_tga(2, 24)[:19])), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("trunc_bmp.bmp", make_bmp(24)[:20])), "unknown")
        self.assertEqual(textures.image_alpha_class(self.write("empty.png", b"")), "unknown")
        self.assertEqual(textures.image_alpha_class(self.root / "missing.png"), "unknown")

    def test_udim_sets(self):
        self.write("rgb.1001.png", make_png(2))
        self.write("rgb.1002.png", make_png(2))
        self.assertEqual(textures.image_alpha_class(self.root / "rgb.<UDIM>.png"), "none")
        self.assertEqual(textures.image_alpha_class(self.root / "rgb.<UDIM>.png", tiles=(1001, 1002)), "none")

        self.write("mixed.1001.png", make_png(2))
        self.write("mixed.1002.png", make_png(6))
        self.assertEqual(textures.image_alpha_class(self.root / "mixed.<UDIM>.png"), "alpha")
        self.assertEqual(textures.image_alpha_class(self.root / "mixed.<UDIM>.png", tiles=(1001, 1002)), "alpha")

        self.assertEqual(textures.image_alpha_class(self.root / "absent.<UDIM>.png"), "unknown")
        self.assertEqual(textures.image_alpha_class(self.root / "absent.<UDIM>.png", tiles=(1001,)), "unknown")

    def test_lru_cache_invalidates_on_file_change(self):
        path = self.write("mutable.png", make_png(2))
        self.assertEqual(textures.image_alpha_class(path), "none")
        # Rewrite with RGBA PNG (different size and mtime).
        rgba = make_png(6)
        path.write_bytes(rgba)
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        self.assertEqual(textures.image_alpha_class(path), "alpha")


class FileHasAlphaTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache = self.root / "cache"
        self.enterContext(mock.patch.dict(os.environ, {"SILICA_TEXTURE_CACHE_DIR": str(self.cache)}))
        self.enterContext(mock.patch.dict(os.environ, {"SILICA_ALPHA_CHECK": "0"}))
        textures._read_image_alpha_class.cache_clear()
        textures._reset_alpha_memo()

    def tearDown(self):
        textures._reset_alpha_memo()

    def write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_none_makes_no_maya_call_and_others_call_once_with_disk_memo(self):
        rgb = self.write("rgb.png", make_png(2))
        rgba = self.write("rgba.png", make_png(6))
        tga32 = self.write("mask.tga", make_tga(2, 32, descriptor=0x08))
        missing = self.root / "missing.png"

        cmds = CountingCmds(maya_version="2027")
        cmds.attrs = {
            "RgbFile.fileHasAlpha": False,
            "RgbaFile.fileHasAlpha": True,
            "TgaFile.fileHasAlpha": False,
            "MissingFile.fileHasAlpha": False,
        }

        # Header proves "none": 0 Maya getAttr calls.
        self.assertFalse(textures.file_has_alpha(cmds, "RgbFile", rgb))
        self.assertEqual(cmds.has_alpha_calls, [])

        # "alpha" and "unknown": each asks Maya once.
        self.assertTrue(textures.file_has_alpha(cmds, "RgbaFile", rgba))
        self.assertFalse(textures.file_has_alpha(cmds, "TgaFile", tga32))
        self.assertEqual(cmds.has_alpha_calls, ["RgbaFile.fileHasAlpha", "TgaFile.fileHasAlpha"])

        # Missing file is never memoized and asks Maya each time.
        self.assertFalse(textures.file_has_alpha(cmds, "MissingFile", missing))
        self.assertEqual(len(cmds.has_alpha_calls), 3)

        # Simulate a fresh Maya session (clear in-memory cache; disk memo must avoid Maya calls).
        textures._reset_alpha_memo()
        self.assertTrue((self.cache / "file_has_alpha.json").is_file())
        cmds2 = CountingCmds(maya_version="2027")
        cmds2.attrs = dict(cmds.attrs)
        self.assertTrue(textures.file_has_alpha(cmds2, "RgbaFile", rgba))
        self.assertFalse(textures.file_has_alpha(cmds2, "TgaFile", tga32))
        self.assertEqual(cmds2.has_alpha_calls, [])

        # Different Maya version invalidates the memo key and asks Maya again.
        textures._reset_alpha_memo()
        cmds3 = CountingCmds(maya_version="2028")
        cmds3.attrs = dict(cmds.attrs)
        self.assertTrue(textures.file_has_alpha(cmds3, "RgbaFile", rgba))
        self.assertEqual(cmds3.has_alpha_calls, ["RgbaFile.fileHasAlpha"])

    def test_disk_memo_tolerates_corrupt_json_and_caps_oldest_entries(self):
        memo_path = self.cache / "file_has_alpha.json"
        memo_path.parent.mkdir(parents=True, exist_ok=True)
        memo_path.write_text("{not valid json", encoding="utf-8")

        rgba1 = self.write("a1.png", make_png(6))
        rgba2 = self.write("a2.png", make_png(6))
        rgba3 = self.write("a3.png", make_png(6))
        cmds = CountingCmds(maya_version="2027")
        cmds.attrs = {"F1.fileHasAlpha": True, "F2.fileHasAlpha": True, "F3.fileHasAlpha": True}

        self.assertEqual(textures._ALPHA_MEMO_LIMIT, 20000)
        with mock.patch.object(textures, "_ALPHA_MEMO_LIMIT", 2):
            self.assertTrue(textures.file_has_alpha(cmds, "F1", rgba1))
            self.assertTrue(textures.file_has_alpha(cmds, "F2", rgba2))
            self.assertTrue(textures.file_has_alpha(cmds, "F3", rgba3))

            # F1 was evicted as the oldest; F2 and F3 remain in the memo on disk.
            textures._reset_alpha_memo()
            cmds2 = CountingCmds(maya_version="2027")
            cmds2.attrs = dict(cmds.attrs)
            self.assertTrue(textures.file_has_alpha(cmds2, "F2", rgba2))
            self.assertTrue(textures.file_has_alpha(cmds2, "F3", rgba3))
            self.assertEqual(cmds2.has_alpha_calls, [])
            self.assertTrue(textures.file_has_alpha(cmds2, "F1", rgba1))
            self.assertEqual(cmds2.has_alpha_calls, ["F1.fileHasAlpha"])

    def test_frame_extension_always_asks_maya(self):
        rgb = self.write("seq.0001.png", make_png(2))
        cmds = CountingCmds(maya_version="2027")
        cmds.attrs = {"Seq.fileHasAlpha": True, "Seq.useFrameExtension": True}
        self.assertTrue(textures.file_has_alpha(cmds, "Seq", rgb))
        self.assertTrue(textures.file_has_alpha(cmds, "Seq", rgb))
        self.assertEqual(cmds.has_alpha_calls, ["Seq.fileHasAlpha", "Seq.fileHasAlpha"])

    def test_shadow_mode_always_asks_maya_and_logs_mismatch(self):
        rgb = self.write("rgb.png", make_png(2))
        rgba = self.write("rgba.png", make_png(6))

        cmds = CountingCmds(maya_version="2027")
        cmds.attrs = {"RgbFile.fileHasAlpha": True, "RgbaFile.fileHasAlpha": True}

        with mock.patch.dict(os.environ, {"SILICA_ALPHA_CHECK": "1"}):
            buf = io.StringIO()
            with redirect_stdout(buf):
                # Header says "none", fake Maya says True -> logs mismatch and returns Maya's True.
                self.assertTrue(textures.file_has_alpha(cmds, "RgbFile", rgb))
            self.assertEqual(cmds.has_alpha_calls, ["RgbFile.fileHasAlpha"])
            self.assertIn(f"[Moldavite] alpha check mismatch: RgbFile {rgb} header=none maya=True", buf.getvalue())

            # Populate memo with True, then flip fake Maya to False -> shadow mode detects memo mismatch.
            self.assertTrue(textures.file_has_alpha(cmds, "RgbaFile", rgba))
            cmds.attrs["RgbaFile.fileHasAlpha"] = False
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertFalse(textures.file_has_alpha(cmds, "RgbaFile", rgba))
            self.assertIn(f"[Moldavite] alpha check mismatch: RgbaFile {rgba} header=alpha maya=False", buf2.getvalue())

    def test_callers_avoid_maya_file_has_alpha_for_rgb_png(self):
        rgb = self.write("albedo.png", make_png(2))
        g = Graph()
        g.add("Surface", "standardSurface")
        g.file("Image", fileTextureName=str(rgb), colorSpace="sRGB", fileHasAlpha=False)
        g.wire("Image.outColor", "Surface.baseColor")
        g.assigned("Surface")

        alpha_reads = []
        orig_get_attr = g.getAttr

        def counting_get_attr(plug, **kwargs):
            if plug.endswith(".fileHasAlpha"):
                alpha_reads.append(plug)
            return orig_get_attr(plug, **kwargs)

        g.getAttr = counting_get_attr
        with fake_resolver(g):
            translator = cm.material_translator(g)
            settings = translator.file_settings("Image")
            self.assertFalse(settings.has_alpha)
            self.assertFalse(cm._has_alpha_channel(g, "Image", translator=translator))
        self.assertEqual(alpha_reads, [])

        # Also check silica_materials_convert loose opacity matching on an RGB PNG.
        opacity_png = self.write("Prop_A.png", make_png(2))
        from test_silica_materials_convert import MayaGraph
        mg = MayaGraph()
        mg.assigned(mg.add("Prop", "lambert"))
        mg_alpha_reads = []
        orig_mg_get = mg.getAttr

        def counting_mg_get(plug, **kwargs):
            if plug.endswith(".fileHasAlpha"):
                mg_alpha_reads.append(plug)
            return orig_mg_get(plug, **kwargs)

        mg.getAttr = counting_mg_get
        report = convert.convert_to_openpbr("all", match_loose=True, extra_texture_folder=opacity_png.parent,
                                            cmds=mg, print_lines=False)
        self.assertEqual(report["converted"], 1)
        self.assertEqual(mg_alpha_reads, [])


class ParallelFilteredImageTests(unittest.TestCase):
    def test_udim_tiles_convert_in_parallel_up_to_four_workers(self):
        g = Graph()
        resolver = self.enterContext(load_resolver(g))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        sources = root / "src"
        sources.mkdir()
        cache = root / "cache"
        self.enterContext(mock.patch.dict(os.environ, {"SILICA_TEXTURE_CACHE_DIR": str(cache)}))
        self.enterContext(mock.patch.object(resolver.pipeline, "find_tool", return_value="oiiotool"))
        filtered = resolver.filtered_cache
        lease = self.enterContext(filtered.TextureLease())
        self.enterContext(mock.patch.object(filtered, "_SESSION_LEASE", lease))

        tiles = (1001, 1002, 1003, 1004, 1005)
        for tile in tiles:
            (sources / f"atlas.{tile}.png").write_bytes(make_png(6))

        barrier = threading.Barrier(4)
        lock = threading.Lock()
        entered = 0
        active = 0
        peak = 0

        def fake_convert(_tool, _source, staged, *_rest):
            nonlocal entered, active, peak
            with lock:
                entered += 1
                ticket = entered
                active += 1
                peak = max(peak, active)
            try:
                if ticket <= 4:
                    barrier.wait(timeout=2.0)
                staged.write_bytes(b"associated-tile")
                return True
            finally:
                with lock:
                    active -= 1

        with mock.patch.object(resolver, "_convert_filtered_copy", side_effect=fake_convert):
            result = resolver._prepare_associated(str(sources / "atlas.<UDIM>.png"), tiles, True)
        self.assertIsNotNone(result)
        self.assertIn("<UDIM>", result)
        self.assertEqual(peak, 4)
        for tile in tiles:
            self.assertTrue(Path(result.replace("<UDIM>", str(tile))).is_file())


class VerifyCorpusHelperTests(unittest.TestCase):
    def test_verify_generated_corpus_builds_cleanly(self):
        import verify_file_alpha

        with tempfile.TemporaryDirectory() as tmp:
            cases = verify_file_alpha._write_generated_corpus(Path(tmp))
            self.assertGreaterEqual(len(cases), 30)
            for label, maya_path, is_udim in cases:
                resolved = textures.udim_template(str(maya_path), 3) if is_udim else str(maya_path)
                cls = textures.image_alpha_class(resolved)
                self.assertIn(cls, ("none", "alpha", "unknown"), label)


if __name__ == "__main__":
    unittest.main()
