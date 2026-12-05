from array import array
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
import silica_pipeline as pipeline

_COVERAGE = (1.0, 0.5, 0.25, 0.0)
_STRAIGHT_RGB = (0.3, 0.5, 0.7)
# Additive RGB under zero alpha (emission on a transparent background): written as RGB 0, as Arnold's
# unpremult_alpha does.
_ADDITIVE_RGB = (0.4, 0.2, 0.1)


def _associated(a):
    return [rgb * a for rgb in _STRAIGHT_RGB] if a else list(_ADDITIVE_RGB)
_EXPECTED_REINHARD = [(144, 168, 184, 255), (144, 168, 184, 128), (144, 168, 184, 64), (0, 0, 0, 0)]

# Include the float32 immediately below the cutoff, whose float32 alpha rounding can produce 1.
_EDGE_ALPHA = (1.0, 0.5, 0.5 / 255, 0.0019607841968536377, 0.4 / 255, 3e-40, 0.0, -0.1,
               float("nan"), float("inf"), float("-inf"))
_EDGE_STRAIGHT = (0.125, 0.375, 0.625)
_EDGE_RGB = [tuple(c * a for c in _EDGE_STRAIGHT) if i < 3 else _ADDITIVE_RGB
             for i, a in enumerate(_EDGE_ALPHA)]
_EDGE_BYTES = b"".join(bytes((32, 96, 159, a)) for a in (255, 128, 1)) + bytes(4 * (len(_EDGE_ALPHA) - 3))


class ExrPixelsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.exr = self.root / "test.exr"
        self.tool = "mock-oiiotool"
        self.names = ("R", "G", "B", "A")
        self.width, self.height, self.x, self.y = 3, 5, -7, 10
        self.strips = []
        runner = patch.object(pipeline.subprocess, "run", side_effect=self.run_oiio)
        self.command = runner.start()
        self.addCleanup(runner.stop)

    def run_oiio(self, argv, **kwargs):
        self.assertEqual(argv[0], self.tool)
        self.assertIn("--no-autopremult", argv)
        if "--info:format=xml" in argv:
            channels = "".join(f"<channelname>{c}</channelname>" for c in self.names)
            return subprocess.CompletedProcess(argv, 0, stdout=f"""
                <ImageSpec><width>{self.width}</width><height>{self.height}</height>
                <x>{self.x}</x><y>{self.y}</y><alpha_channel>3</alpha_channel>
                <channelnames>{channels}</channelnames></ImageSpec>""")
        for index, arg in enumerate(argv):
            if arg == "--ch":
                channels = argv[index + 1].split(",")
                self.assertTrue(all(ch.isdigit() for ch in channels))
                names = [self.names[int(ch)] for ch in channels]
            if arg == "--cut":
                geometry = argv[index + 1]
                w, h, x, y = map(int, re.fullmatch(r"(\d+)x(\d+)([+-]\d+)([+-]\d+)", geometry).groups())
            if arg == "-o":
                target = Path(argv[index + 1])
                if target.suffix != ".pfm":
                    target.write_bytes(b"mock encoded still")
                    continue
                c = len(names)
                self.assertEqual((w, x), (self.width, self.x))
                self.assertLess(w * h * c * 4, pipeline._PFM_LIMIT)
                self.strips.append((tuple(names), y, h))
                bottom_up = [self.value(row - self.y, col, name)
                             for row in range(y + h - 1, y - 1, -1)
                             for col in range(w) for name in names]
                # Exercise both endian encodings and both PFM channel counts.
                magic, endian, scale = ("Pf", ">", "1.0") if c == 1 else ("PF", "<", "-1.0")
                target.write_bytes(f"{magic}\n{w} {h}\n{scale}\n".encode() +
                                   struct.pack(f"{endian}{len(bottom_up)}f", *bottom_up))
        return subprocess.CompletedProcess(argv, 0, stdout="")

    def value(self, row, col, name):
        return row * 100 + col * 10 + self.names.index(name)

    def read_flat(self, channels, byte_limit):
        with patch.object(pipeline, "_PFM_LIMIT", byte_limit):
            w, h, flat = pipeline.read_exr_pixels(self.exr, self.tool, channels, directory=self.root, as_array=True)
        self.assertEqual((w, h), (self.width, self.height))
        self.assertEqual(list(self.root.glob(".silica-pixels-*")), [])
        return list(flat)

    def test_one_channel_partial_strip_and_nonzero_origin(self):
        flat = self.read_flat(("A",), 25)
        self.assertEqual(self.strips, [(("A",), 10, 2), (("A",), 12, 2), (("A",), 14, 1)])
        self.assertEqual(flat, [self.value(y, x, "A") for y in range(5) for x in range(3)])

    def test_four_channels_use_three_and_one_channel_strips(self):
        flat = self.read_flat((2, 0, 1, "A"), 73)
        rgb = ("B", "R", "G")
        self.assertEqual(self.strips, [(rgb, 10, 2), (rgb, 12, 2), (rgb, 14, 1), (("A",), 10, 5)])
        self.assertEqual(flat, [self.value(y, x, c) for y in range(5) for x in range(3) for c in (*rgb, "A")])

    def test_exact_limit_starts_a_new_strip(self):
        self.read_flat(("R", "G", "B"), 72)
        self.assertEqual([height for _, _, height in self.strips], [1] * 5)

    def test_digit_strings_are_indices_like_oiiotool(self):
        # Callers pass oiiotool-style "0,1,2"; a digit string is an index unless a channel has that name.
        flat = self.read_flat(tuple("2,0,1".split(",")), 73)
        self.assertEqual(self.strips[0][0], ("B", "R", "G"))
        self.assertEqual(flat[:3], [self.value(0, 0, c) for c in ("B", "R", "G")])
        with self.assertRaisesRegex(ValueError, "Missing channels"):
            self.read_flat(("9",), 73)

    def test_missing_channel_is_not_silently_filled(self):
        with self.assertRaisesRegex(ValueError, "Missing channels"):
            self.read_flat(("Z",), 73)
        self.assertEqual(self.strips, [])

    def test_channel_names_that_look_like_indices(self):
        self.names = ("1", "0", "A")
        flat = self.read_flat(("0", "1", 0, "A"), 73)
        self.assertEqual(flat[:4], [1, 0, 0, 2])

    def test_ffmpeg_fallback_reorders_bottom_up_pixels_on_the_pipe(self):
        pfm = b"PF\n1 2\n-1.0\n" + struct.pack("<6f", 4, 5, 6, 1, 2, 3)
        with patch.object(pipeline.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=pfm)):
            w, h, pixels = pipeline.read_exr_pixels(self.exr, None, (0,), ffmpeg="ffmpeg", as_array=True)
        self.assertEqual((w, h, list(pixels)), (1, 2, [1, 4]))

    def test_direct_display_respects_alpha_and_encoder_options(self):
        png = self.exr.with_suffix(".png")
        with patch.object(pipeline, "read_exr_pixels", side_effect=AssertionError("read float pixels")):
            pipeline.exr_to_image(self.exr, png, {"oiiotool": self.tool}.get, tonemap="linear_srgb",
                                  exposure=2.0, gamma=1.0, image_quality=30, transparent_bg=True)
        self.assertEqual(png.read_bytes(), b"mock encoded still")
        argv = self.command.call_args.args[0]
        # Linear sRGB ignores the exposure setting; the only --mulc builds the zero-coverage mask.
        self.assertEqual([argv[i + 1] for i, arg in enumerate(argv) if arg == "--mulc"], ["1e38"])
        self.assertEqual(argv[argv.index("--fixnan") + 1], "black")
        self.assertEqual(float(argv[argv.index("--subc") + 1]), 0.5 / 255)
        append = [i for i, arg in enumerate(argv) if arg == "--chappend"]
        self.assertLess(append[0], argv.index("--unpremult"))
        self.assertLess(argv.index("--unpremult"), append[1])
        self.assertIn("oiio:UnassociatedAlpha", argv)
        self.assertLess(argv.index("--eraseattrib"), argv.index("oiio:UnassociatedAlpha"))
        self.assertEqual(argv[argv.index("png:compressionLevel") + 1], "6")

    def test_direct_display_passes_indices_with_numeric_channel_names(self):
        self.names = ("1", "0", "A")
        png = self.exr.with_suffix(".png")
        self.assertTrue(pipeline._write_exr_display(self.exr, png, self.tool, tonemap="reinhard", exposure=1.3,
                                                     gamma=2.2, fmt="png", quality=90, alpha=True))
        argv = self.command.call_args.args[0]
        self.assertEqual([argv[i + 1] for i, arg in enumerate(argv) if arg == "--ch"],
                         ["0,1,2", "2", "0,1,2", "0,0,0"])

    def test_python_display_unpremultiplies_after_denoise_mix(self):
        source = array("f", (rgb for a in _COVERAGE for rgb in _associated(a)))
        alpha = array("f", _COVERAGE)

        def read(_path, _tool, channels, **_kwargs):
            return 4, 1, alpha if channels == ("A",) else source

        for scalar in (False, True):
            with self.subTest(scalar=scalar), \
                    patch.object(pipeline, "read_exr_pixels", side_effect=read), \
                    patch.object(pipeline, "write_image8",
                                 side_effect=lambda path, pixels, *_args, **_kwargs: path.write_bytes(pixels)) as write, \
                    patch.dict(sys.modules, {"numpy": None}) if scalar else nullcontext():
                def denoise(rgb):
                    return None if rgb is None else rgb * 1.5

                # Vector mix scales the associated RGB by 1.25 before exposure of 1.04.
                pipeline.exr_to_image(self.exr, self.exr.with_suffix(".png"), {"oiiotool": self.tool}.get,
                                      tonemap="reinhard", exposure=1.3 if scalar else 1.04,
                                      transparent_bg=True, denoise_rgb=denoise, denoise_mix=50)
                self.assertEqual(write.call_args.args[1], bytes(c for pixel in _EXPECTED_REINHARD for c in pixel))
                self.assertTrue(write.call_args.kwargs["alpha"])


class StraightAlphaTest(unittest.TestCase):
    def test_straight_rgb_and_visibility(self):
        import numpy as np

        rgb = np.array([_EDGE_RGB], dtype=np.float32)
        alpha = np.array([_EDGE_ALPHA], dtype=np.float32)
        with np.errstate(all="raise"):
            straight, visible = pipeline.straight_rgb_np(rgb, alpha)
        np.testing.assert_array_equal(visible[0], [True] * 3 + [False] * (len(_EDGE_ALPHA) - 3))
        np.testing.assert_allclose(straight[0, :3], [_EDGE_STRAIGHT] * 3)
        np.testing.assert_array_equal(straight[0, 3:], 0)
        np.testing.assert_array_equal(rgb, np.array([_EDGE_RGB], dtype=np.float32))

    def _display_bytes(self, rgb, alpha, w, h, *, postfx=None):
        with patch.object(pipeline, "write_image8") as write:
            pipeline._float_to_image(rgb, w, h, Path("out.png"), ffmpeg=None, oiiotool="oiiotool",
                                     tonemap="linear_srgb", exposure=1, fmt="png", image_quality=100,
                                     gamma=1.0, raw_data=None, denoise_mix=100, postfx=postfx,
                                     alpha_data=alpha, associated_alpha=True)
        self.assertTrue(write.call_args.kwargs["alpha"])
        return write.call_args.args[1]

    def test_numpy_and_scalar_agree_at_alpha_cutoff(self):
        rgb = array("f", (c for pixel in _EDGE_RGB for c in pixel))
        alpha = array("f", _EDGE_ALPHA)
        for scalar in (False, True):
            with self.subTest(scalar=scalar), patch.dict(sys.modules, {"numpy": None}) if scalar else nullcontext():
                self.assertEqual(self._display_bytes(rgb, alpha, len(alpha), 1), _EDGE_BYTES)

    def test_invisible_emission_does_not_bloom_into_opaque_black(self):
        import numpy as np

        rgb = np.zeros((16, 16, 3), dtype=np.float32)
        rgb[0, 0] = 100
        alpha = np.ones((16, 16), dtype=np.float32)
        postfx = {"enabled": True, "bloom_intensity": 1.0}
        self.assertGreater(self._display_bytes(rgb, alpha, 16, 16, postfx=postfx)[4], 0)
        alpha[0, 0] = 0
        self.assertEqual(self._display_bytes(rgb, alpha, 16, 16, postfx=postfx), b"\0" * 4 + b"\0\0\0\xff" * 255)

        # Display grading lifts black, including zero-alpha pixels, before the final mask.
        postfx["contrast"] = -1.0
        pixels = self._display_bytes(rgb, alpha, 16, 16, postfx=postfx)
        self.assertEqual(pixels[:4], b"\0" * 4)
        self.assertGreater(pixels[4], 0)


class RealExrDisplayTest(unittest.TestCase):
    def _tools(self):
        candidates = (Path.home() / "silica-build/cycles/install-maya/bin/oiiotool",
                      Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"))
        tools = [str(tool) for tool in candidates if tool.is_file()]
        if not tools and (tool := pipeline.find_tool("oiiotool")):
            tools.append(tool)
        if not tools:
            self.skipTest("oiiotool unavailable")
        return tools

    def test_alpha_cutoff_is_identical_in_real_oiio_and_python(self):
        tools = self._tools()
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            width = len(_EDGE_ALPHA)
            rgb = root / "rgb.pfm"
            alpha = root / "alpha.pfm"
            rgb.write_bytes(f"PF\n{width} 1\n-1.0\n".encode() +
                            struct.pack(f"<{width * 3}f", *(c for pixel in _EDGE_RGB for c in pixel)))
            alpha.write_bytes(f"Pf\n{width} 1\n-1.0\n".encode() + struct.pack(f"<{width}f", *_EDGE_ALPHA))
            exr = root / "coverage.exr"
            for tool in tools:
                with self.subTest(tool=tool):
                    subprocess.run([tool, rgb, alpha, "--chappend", "--chnames", "R,G,B,A",
                                    "-d", "float", "-o", exr], check=True, capture_output=True)
                    direct, python = (root / name for name in ("direct.png", "python.png"))
                    settings = dict(tonemap="linear_srgb", gamma=1.0, transparent_bg=True)
                    with patch.object(pipeline, "read_exr_pixels", side_effect=AssertionError("direct path fell back")):
                        pipeline.exr_to_image(exr, direct, {"oiiotool": tool}.get, **settings)
                    with patch.object(pipeline, "_write_exr_display", return_value=False):
                        pipeline.exr_to_image(exr, python, {"oiiotool": tool}.get, **settings)
                    for path in (direct, python):
                        with Image.open(path) as image:
                            self.assertEqual(image.tobytes(), _EDGE_BYTES)

    def test_direct_and_python_stills_round_trip_with_straight_alpha(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        tools = self._tools()
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, tool in enumerate(tools):
                with self.subTest(tool=tool):
                    self.check_round_trip(root / str(index), tool, Image)

    def check_round_trip(self, root, tool, image_module):
        root.mkdir()

        def run(*args):
            return subprocess.run([tool, *args], capture_output=True, text=True, check=True).stdout

        exr = root / "associated.exr"
        patterns = []
        for a in _COVERAGE:
            rgba = (*_associated(a), a)
            patterns += ["--pattern", "constant:color=" + ",".join(map(str, rgba)), "1x1", "4"]
        run(*patterns, "--mosaic", "4x1", "--attrib", "oiio:ColorSpace", "ACEScg",
            "--attrib", "ImageDescription", "inherited-exr", "--attrib", "png:compressionLevel", "9",
            "--compression", "zip", "-o", exr)
        source_info = run("--info", "-v", exr)
        self.assertIn('compression: "zip"', source_info)
        self.assertIn("oiio:ColorSpace", source_info)
        formats = ["png", "tiff"]
        if re.search(r"Output formats supported:[^\n]*\bwebp\b", run("--help")):
            formats.append("webp")
        for fmt in formats:
            with self.subTest(fmt=fmt):
                paths = (root / f"direct.{fmt}", root / f"python.{fmt}")
                settings = dict(tonemap="reinhard", exposure=1.3, image_quality=100,
                                image_format=fmt, transparent_bg=True)
                tools = {"oiiotool": tool}.get
                with patch.object(pipeline, "read_exr_pixels", side_effect=AssertionError("direct path fell back")):
                    pipeline.exr_to_image(exr, paths[0], tools, **settings)
                with patch.object(pipeline, "_write_exr_display", return_value=False):
                    pipeline.exr_to_image(exr, paths[1], tools, **settings)
                pixels = []
                for still in paths:
                    with image_module.open(still) as image:
                        self.assertEqual(image.mode, "RGBA")
                        pixels.append([image.getpixel((x, 0)) for x in range(4)])
                        if fmt == "tiff":
                            self.assertEqual(image.tag_v2[338], (2,))
                            self.assertIn('compression: "lzw"', run("--info", "-v", still))
                        if fmt == "png":
                            data = still.read_bytes()
                            self.assertEqual(data[data.index(b"IDAT") + 5] >> 6, 0)  # zlib level 0
                            self.assertTrue({"srgb", "gamma", "chromaticity", "icc_profile"}.isdisjoint(image.info))
                    output_info = run("--info", "-v", still)
                    self.assertNotIn("inherited-exr", output_info)
                    self.assertNotIn('compression: "zip"', output_info)
                    self.assertNotIn("ACEScg", output_info)
                    self.assertNotIn("lin_ap1_scene", output_info)
                    self.assertEqual([pixel[3] for pixel in pixels[-1]], [255, 128, 64, 0])
                if fmt == "webp":
                    # Lossy WebP (the quality setting is kept for transparent stills): within 2 levels where
                    # alpha > 0; under alpha 0 libwebp may store any RGB, which straight alpha never shows.
                    for image_pixels in pixels:
                        self.assertEqual([pixel[3] for pixel in image_pixels], [255, 128, 64, 0])
                        delta = max(abs(a - b) for got, want in zip(image_pixels, _EXPECTED_REINHARD)
                                    if want[3] for a, b in zip(got[:3], want[:3]))
                        self.assertLessEqual(delta, 2)
                    continue
                delta = max(abs(a - b) for lhs, rhs in zip(*pixels) for a, b in zip(lhs, rhs))
                self.assertLessEqual(delta, 1)
                for image_pixels in pixels:
                    self.assertEqual(image_pixels, _EXPECTED_REINHARD)


class CustomOcioStillTest(unittest.TestCase):
    def test_exr_to_image_warns_once_when_settings_disable_custom_ocio(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for bg, postfx, settings in [(True, False, "Transparent Background"),
                                         (False, True, "Post-FX"),
                                         (True, True, "Transparent Background and Post-FX")]:
                stream = StringIO()
                with self.subTest(settings=settings), patch("sys.stdout", stream), \
                        patch.object(pipeline, "apply_ocio_to_image") as ocio, \
                        patch.object(pipeline, "_write_exr_display", return_value=False), \
                        patch.object(pipeline, "read_exr_pixels", return_value=(1, 1, None)), \
                        patch.object(pipeline, "_float_to_image", side_effect=lambda *args, **kwargs: args[3].touch()):
                    pipeline.exr_to_image(root / "in.exr", root / "out.png", {"oiiotool": "/tool/oiiotool"}.get,
                                          ocio_config="custom.ocio", transparent_bg=bg, postfx={"enabled": postfx})
                    ocio.assert_not_called()
                self.assertEqual(stream.getvalue(), f"[Moldavite] Custom OCIO view disabled by {settings}.\n")

    def test_custom_ocio_stills_are_eight_bit_with_silica_options(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "in.exr").write_bytes(b"exr")
            (root / "config.ocio").write_text("ocio_profile_version: 2\n")
            for fmt in ("tiff", "png"):
                with self.subTest(fmt=fmt), \
                        patch.object(pipeline.subprocess, "run",
                                     return_value=subprocess.CompletedProcess([], 0, "", "")) as run, \
                        patch.object(pipeline, "complete_file", return_value=True):
                    self.assertTrue(pipeline.apply_ocio_to_image(
                        root / "in.exr", root / f"out.{fmt}", "/tool/oiiotool", str(root / "config.ocio"),
                        "sRGB", "Film", image_format=fmt, image_quality=90))
                    cmd = run.call_args.args[0]
                    tail = cmd[cmd.index("--ociodisplay") + 3:]
                    self.assertEqual(tail, ["--eraseattrib", ".*", "-d", "uint8",
                                            *pipeline._still_options(fmt, 90), "-o", str(root / f"out.{fmt}")])


if __name__ == "__main__":
    unittest.main()
