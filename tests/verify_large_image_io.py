#!/usr/bin/env python3
"""Headless image I/O regression. Run with --oiiotool PATH to select a build."""
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import zlib

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import silica_pipeline as pipeline

SIZES = [(1920, 1080), (3840, 2160), (4096, 2160), (7680, 4320)]
READER_SIZES = [(4096, 2048), (8192, 4096)]


def gradient_pfm(path, width, height):
    with path.open("wb") as stream:
        stream.write(f"PF\n{width} {height}\n-1.0\n".encode("ascii"))
        for y in reversed(range(height)):
            rgb = y / (height - 1)
            stream.write(struct.pack("<3f", rgb, rgb, rgb) * width)


def exr_blocks(path, np):
    """Decode ZIP scanline float EXR blocks independently of the product reader."""
    def cstring(stream):
        value = bytearray()
        while char := stream.read(1):
            if char == b"\0":
                return value.decode("ascii")
            value += char
        raise ValueError("Truncated EXR header")

    with path.open("rb") as stream:
        assert stream.read(4) == b"\x76\x2f\x31\x01"
        stream.read(4)  # version
        attributes = {}
        while name := cstring(stream):
            cstring(stream)  # type
            size, = struct.unpack("<I", stream.read(4))
            attributes[name] = stream.read(size)
        assert attributes["compression"] == b"\x03"  # ZIP, 16 scanlines
        channels = []
        data = attributes["channels"]
        while data[0]:
            end = data.index(0)
            channels.append(data[:end].decode("ascii"))
            assert data[end + 1:end + 5] == b"\x02\0\0\0"  # float
            data = data[end + 17:]
        left, top, right, bottom = struct.unpack("<4i", attributes["dataWindow"])
        width = right - left + 1
        count = (bottom - top + 16) // 16
        offsets = struct.unpack(f"<{count}Q", stream.read(count * 8))
        for offset in offsets:
            stream.seek(offset)
            y, size = struct.unpack("<iI", stream.read(8))
            data = stream.read(size)
            rows = min(16, bottom - y + 1)
            if size < rows * width * len(channels) * 4:
                predicted = np.frombuffer(zlib.decompress(data), dtype=np.uint8).copy()
                predicted[1:] -= 128
                np.cumsum(predicted, dtype=np.uint8, out=predicted)
                half = (predicted.size + 1) // 2
                interleaved = np.empty_like(predicted)
                interleaved[::2], interleaved[1::2] = predicted[:half], predicted[half:]
                data = interleaved
            pixels = np.frombuffer(data, dtype="<f4").reshape(rows, len(channels), width)
            yield y - top, channels, pixels


def verify_exr(path, expected, np, actual=None):
    """expected: one row profile for every channel, or a {channel: row profile} dict."""
    for row, channels, block in exr_blocks(path, np):
        for index, name in enumerate(channels):
            plane = block[:, index, :]
            want = expected[name] if isinstance(expected, dict) else expected
            assert np.all(np.abs(plane - want[row:row + len(plane), None]) <= 1e-6), (path, row, name)
            if actual is not None:
                assert np.array_equal(plane, actual[row:row + len(plane), :, "RGBA".index(name)]), (path, row, name)


def verify_still(path, expected, width, height, image_format, np, Image, expected_alpha=None):
    alpha = image_format != "jpeg"
    lossy = image_format in ("jpeg", "webp")
    tolerance = {"jpeg": 2, "webp": 4}.get(image_format, 0)
    row_values = []
    max_error = 0
    with Image.open(path) as image:
        assert image.size == (width, height), (path, image.size)
        assert image.mode == ("RGBA" if alpha else "RGB"), (path, image.mode)
        for y in range(0, height, 64):
            block = np.asarray(image.crop((0, y, width, min(height, y + 64))))
            target = expected[y:y + len(block), None, None]
            error = np.abs(block[:, :, :3].astype(np.int16) - target).max()
            max_error = max(max_error, int(error))
            row_values.extend(block[:, :, :3].mean(axis=(1, 2)))
            if alpha:
                alpha_target = (expected if expected_alpha is None else expected_alpha)[y:y + len(block), None]
                assert np.all(block[:, :, 3] == alpha_target), (path, "alpha", y)
    assert max_error <= tolerance, (path, max_error, tolerance)
    rows = np.asarray(row_values)
    # Lossy codecs can ring near a step. Across wider steps the ramp must still rise.
    stride = max(1, height // 24) if lossy else 1
    assert np.all(rows[stride:] >= rows[:-stride]), (path, "row order")
    return max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool")
    parser.add_argument("--skip-webp", action="store_true", help="Select for builds without a WebP writer.")
    args = parser.parse_args()
    oiiotool = args.oiiotool or pipeline.find_tool("oiiotool")
    try:
        if not oiiotool:
            raise FileNotFoundError("oiiotool")
        version = subprocess.run([oiiotool, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"SKIP: oiiotool unavailable ({exc})")
        return
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        print(f"SKIP: {exc}")
        return

    print(f"oiiotool {version}", flush=True)
    if args.skip_webp:
        print("SKIP: WebP disabled for this build", flush=True)
    with TemporaryDirectory(prefix=".silica-io-check-", dir=PROJECT) as scratch:
        stage = Path(scratch)
        pfm, exr = stage / "gradient.pfm", stage / "gradient.exr"
        for width, height in READER_SIZES:
            gradient_pfm(pfm, width, height)
            expected = (np.arange(height, dtype=np.float64) / (height - 1)).astype(np.float32)
            start = perf_counter()
            pipeline._image_command(oiiotool, pfm, "-d", "float", "--compression", "zip", "-o", exr)
            verify_exr(exr, expected, np)
            print(f"{width}x{height} PFM read and independent EXR check: {perf_counter()-start:.2f}s", flush=True)

        for width, height in SIZES:
            gradient_pfm(pfm, width, height)
            # Straight colour g rises down the image, alpha a = 1 - 0.4 g falls: the EXR holds associated RGB g*a.
            # A transparent still holds g (RGB / A) and a; an opaque JPEG holds g*a. All change every row.
            g = (np.arange(height, dtype=np.float64) / (height - 1)).astype(np.float32)
            a = (1 - 0.4 * g.astype(np.float64)).astype(np.float32)
            expected = {"R": g * a, "G": g * a, "B": g * a, "A": a}
            pipeline._image_command(oiiotool, pfm, "--label", "g",
                                    "g", "--ch", "R", "--mulc", "-0.4", "--addc", "1", "--chnames", "A",
                                    "--label", "a", "g", "a", "--ch", "A,A,A", "--chnames", "R,G,B", "--mul",
                                    "a", "--chappend", "--chnames", "R,G,B,A",
                                    "-d", "float", "--compression", "zip", "-o", exr)
            start = perf_counter()
            actual = pipeline.read_exr_pixels(exr, oiiotool, ("R", "G", "B", "A"), directory=stage)
            verify_exr(exr, expected, np, actual)
            del actual
            print(f"{width}x{height} float RGBA read and independent EXR check: {perf_counter()-start:.2f}s", flush=True)
            straight = (g.astype(np.float64) * 255 + 0.5).astype(np.int16)
            associated = ((g * a).astype(np.float64) * 255 + 0.5).astype(np.int16)
            # 255 a = 255 - 102 y / (height - 1) never ends in exactly .5 at these heights (1 - g/2 did: 247.5 at
            # 4K row 127, where the encoder's rounding of the float32 value and this one differ).
            coverage = (a.astype(np.float64) * 255 + 0.5).astype(np.int16)
            for fmt in ("png", "jpeg", "tiff", "webp"):
                if fmt == "webp" and args.skip_webp:
                    continue
                path = stage / ("output" + pipeline.image_ext(fmt))
                start = perf_counter()
                with patch.object(pipeline, "read_exr_pixels", side_effect=AssertionError("Expected direct output")):
                    pipeline.exr_to_image(exr, path, {"oiiotool": oiiotool}.get, tonemap="linear_srgb", gamma=1.0,
                                          image_format=fmt, transparent_bg=True)
                error = verify_still(path, associated if fmt == "jpeg" else straight, width, height, fmt, np,
                                     Image, expected_alpha=coverage)
                print(f"  {fmt}: {perf_counter()-start:.2f}s, max RGB error {error}", flush=True)


if __name__ == "__main__":
    main()
