from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
import silica_pipeline as pipeline
import silica_sequence as sequence


class VideoSourceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_mixed_sequence_uses_only_complete_exrs_of_the_selected_type(self):
        for denoise, mix in ((False, 100), (True, 100), (True, 0)):
            with self.subTest(denoise=denoise, mix=mix):
                root = self.root / f"{denoise}-{mix}"
                root.mkdir()
                items = []
                for frame in range(3):
                    exr = root / f"{frame}.exr"
                    image = exr.with_suffix(".tif")
                    image.write_bytes(b"straight still")
                    items.append({"image": image, "exr": exr})
                    selected, other = exr, pipeline.denoised_exr_path(exr)
                    if denoise and mix:
                        selected, other = other, selected
                    other.write_bytes(b"wrong EXR")
                    if frame == 0:
                        selected.write_bytes(b"EXR")
                        expected_source = selected
                    if frame == 1:
                        selected.touch()

                job = {"image_format": "tiff", "image_quality": 75, "transparent_background": True,
                       "denoise": denoise, "denoise_mix": mix, "gamma": 2.0, "exposure": 1.4,
                       "tonemap": "reinhard", "postfx": {"enabled": True}, "ocio_config": "view.ocio",
                       "ocio_display": "Display", "ocio_view": "View"}
                tools = {"oiiotool": "oiiotool"}.get

                def encode(argv, **kwargs):
                    pattern = argv[argv.index("-i") + 1]
                    targets = [Path(pattern % frame) for frame in range(3)]
                    self.assertEqual([p.read_bytes() for p in targets], [b"EXR", b"straight still", b"straight still"])
                    self.assertTrue(all(p.suffix == ".png" and not p.is_symlink() for p in targets))
                    self.assertTrue(targets[0].parent.name.startswith(".silica-video-"))
                    Path(argv[-1]).write_bytes(b"video")
                    return subprocess.CompletedProcess(argv, 0, stderr="")

                with mock.patch.object(pipeline, "exr_to_image",
                                       side_effect=lambda source, target, *a, **kw: target.write_bytes(source.read_bytes())) as convert, \
                        mock.patch.object(pipeline, "_composite_straight_still",
                                          side_effect=lambda image, target, _: target.write_bytes(image.read_bytes())) as composite, \
                        mock.patch.object(pipeline.subprocess, "run", side_effect=encode), \
                        mock.patch.object(pipeline, "still_has_alpha", return_value=True), \
                        redirect_stdout(StringIO()) as log:
                    sequence.encode_video(items, job, root / "video.mp4", "ffmpeg", tools)
                self.assertEqual(convert.call_count, 1)
                args, settings = convert.call_args
                self.assertEqual((args[0], args[2]), (expected_source, tools))
                # The still never used the custom OCIO view (transparency drops it), so neither does the video.
                self.assertEqual(settings, {**sequence.display_settings(job), "image_format": "png", "transparent_bg": False,
                                            "ocio_config": ""})
                # Resolved on both sides: macOS's temporary folder is /var, a symlink to /private/var.
                self.assertEqual([Path(call.args[0]).resolve() for call in composite.call_args_list],
                                 [Path(item["image"]).resolve() for item in items[1:]])
                warning, = log.getvalue().splitlines()
                self.assertTrue(warning.startswith("[Moldavite]"))
                self.assertIn("2 of 3 frames", warning)
                self.assertIn("Semi-transparent edges and translucent objects are darker than the render", warning)
                self.assertIn("Turn off Transparent Background or keep the EXRs", warning)
                self.assertFalse(list(root.glob(".silica-video-*")))

    def test_existing_sequences_route_by_what_the_stills_hold(self):
        """Encode Existing: the route follows the stills' alpha, not today's Transparent Background setting."""
        for transparent_now, stills_have_alpha, warned in ((False, True, True), (True, False, False)):
            with self.subTest(transparent_now=transparent_now, stills_have_alpha=stills_have_alpha):
                root = self.root / f"{transparent_now}-{stills_have_alpha}"
                root.mkdir()
                items = []
                for frame in range(2):
                    exr = root / f"shot.{frame + 1:04d}.exr"
                    exr.write_bytes(b"EXR")
                    image = exr.with_suffix(".png")
                    image.write_bytes(b"still")
                    items.append({"image": image, "exr": exr})
                    # The record of a still written with the other Transparent Background setting.
                    job_then = {"image_format": "png", "transparent_background": not transparent_now}
                    pipeline.write_json(sequence.record_path(exr), {
                        "render_version": "v", "image_version": sequence.image_version("v", job_then)})
                job = {"image_format": "png", "transparent_background": transparent_now}

                def encode(argv, **_kwargs):
                    Path(argv[-1]).write_bytes(b"video")
                    return subprocess.CompletedProcess(argv, 0, stderr="")

                with mock.patch.object(pipeline, "exr_to_image") as convert, \
                        mock.patch.object(pipeline, "_composite_straight_still",
                                          side_effect=lambda image, target, _: target.write_bytes(b"x")) as composite, \
                        mock.patch.object(pipeline, "still_has_alpha", return_value=stills_have_alpha), \
                        mock.patch.object(pipeline.subprocess, "run", side_effect=encode), \
                        redirect_stdout(StringIO()) as log:
                    sequence.encode_video(items, job, root / "video.mp4", "ffmpeg", {}.get, check_records=True)
                convert.assert_not_called()  # the records do not match today's settings
                self.assertEqual(composite.call_count, 2)
                self.assertEqual("2 of 2 frames" in log.getvalue(), warned, log.getvalue())

    def test_existing_sequences_require_current_still_and_selected_exr_stamps(self):
        for denoise in (False, True):
            with self.subTest(denoise=denoise):
                job = {"image_format": "png", "transparent_background": True, "denoise": denoise}
                items = []
                for frame, edit in enumerate((None, "still", "exr", "unstamped")):
                    exr = self.root / f"{denoise}-{frame}.exr"
                    image = exr.with_suffix(".png")
                    source = pipeline.denoised_exr_path(exr) if denoise else exr
                    for path in (image, exr, source):
                        path.write_bytes(b"original output")
                    stamps = {str(path): sequence.file_stamp(path) for path in (image, exr, source)}
                    if edit == "unstamped":
                        del stamps[str(source)]
                    pipeline.write_json(sequence.record_path(exr), {
                        "render_version": "v", "image_version": sequence.image_version("v", job), "outputs": stamps,
                    })
                    if edit in ("still", "exr"):
                        (image if edit == "still" else source).write_bytes(b"unrelated replacement")
                    items.append({"image": image, "exr": exr})
                    if edit is None:
                        expected_source = source

                def encode(argv, **_kwargs):
                    Path(argv[-1]).write_bytes(b"video")
                    return subprocess.CompletedProcess(argv, 0, stderr="")

                with mock.patch.object(pipeline, "exr_to_image") as convert, \
                        mock.patch.object(pipeline, "_composite_straight_still") as composite, \
                        mock.patch.object(pipeline, "still_has_alpha", return_value=True), \
                        mock.patch.object(pipeline.subprocess, "run", side_effect=encode), \
                        redirect_stdout(StringIO()) as log:
                    sequence.encode_video(items, job, self.root / "video.mp4", "ffmpeg", {}.get, check_records=True)
                self.assertEqual([call.args[0] for call in convert.call_args_list], [expected_source])
                self.assertEqual([call.args[0] for call in composite.call_args_list],
                                 [item["image"].resolve() for item in items[1:]])
                self.assertIn("3 of 4 frames", log.getvalue())

    def test_still_has_alpha_reads_png_tiff_and_webp_headers(self):
        oiiotool = Path.home() / "silica-build/cycles/install-maya/bin/oiiotool"
        if not oiiotool.is_file():
            self.skipTest("oiiotool unavailable")
        pixels = {False: bytes([10, 20, 30] * 4), True: bytes([10, 20, 30, 128] * 4)}
        for fmt in ("png", "tiff", "webp"):
            for alpha in (False, True):
                with self.subTest(fmt=fmt, alpha=alpha):
                    path = self.root / f"still-{alpha}.{fmt}"
                    pipeline.write_image8(path, pixels[alpha], 2, 2, oiiotool=str(oiiotool), image_format=fmt,
                                          alpha=alpha)
                    self.assertEqual(pipeline.still_has_alpha(path), alpha)
        for alpha in (False, True):  # lossless WebP (VP8L) carries its alpha bit in the bitstream header
            with self.subTest(fmt="webp lossless", alpha=alpha):
                path = self.root / f"lossless-{alpha}.webp"
                colour = "0.1,0.2,0.3,0.5" if alpha else "0.1,0.2,0.3"
                subprocess.run([str(oiiotool), "--pattern", f"constant:color={colour}", "2x2", "4" if alpha else "3",
                                "-d", "uint8", "--compression", "lossless", "-o", str(path)], check=True)
                self.assertEqual(path.read_bytes()[12:16], b"VP8L")
                self.assertEqual(pipeline.still_has_alpha(path), alpha)
        self.assertFalse(pipeline.still_has_alpha(self.root / "missing.png"))

    def test_opaque_sequences_use_stills_directly(self):
        for suffix, transparent in ((".png", False), (".jpg", True)):
            with self.subTest(suffix=suffix, transparent=transparent):
                still = self.root / f"shot.0001{suffix}"
                output = self.root / "out.mp4"
                job = {"transparent_background": transparent, "fps": 30}
                with mock.patch.object(pipeline, "encode_frames") as encode:
                    sequence.encode_video([{"image": still}], job, output, "ffmpeg", {}.get, check_records=True)
                encode.assert_called_once_with([still], output, "ffmpeg", 30, "h264", crf=18, preset="medium")


class VideoAlphaTest(unittest.TestCase):
    codecs = (
        ("h264", "mp4", ["-c:v", "libx264", "-crf", "18", "-preset", "medium",
                         "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
        ("prores", "mov", ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]),
    )

    def setUp(self):
        self.ffmpeg = pipeline.find_tool("ffmpeg")
        if not self.ffmpeg:
            self.skipTest("ffmpeg unavailable")
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def run_ffmpeg(self, *args):
        result = subprocess.run([self.ffmpeg, "-y", "-loglevel", "error", *args], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        return result.stdout

    def decode(self, path, pixel_format="rgb24"):
        return self.run_ffmpeg("-i", path, "-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1")

    def test_transparent_exr_video_and_missing_exr_fallback(self):
        oiiotool = pipeline.find_tool("oiiotool")
        if not oiiotool:
            self.skipTest("oiiotool unavailable")
        tools = {"ffmpeg": self.ffmpeg, "oiiotool": oiiotool}.get
        coverage = (1, 0.5, 0.25, 0)
        orders = (coverage, coverage[::-1])
        job = {"transparent_background": True, "tonemap": "linear_srgb"}
        display = sequence.display_settings(job)
        items, opaque, fallback = [], bytearray(), bytearray()
        for frame, order in zip((1, 3), orders):
            exr = self.root / f"shot.{frame:04d}.exr"
            still = exr.with_suffix(".png")
            reference = self.root / f"opaque.{frame:04d}.png"
            patterns = []
            for alpha in order:
                rgba = (*(c * alpha for c in (0.2, 0.6, 0.9)), alpha)
                patterns += ["--pattern", "constant:color=" + ",".join(map(str, rgba)), "16x16", "4"]
            subprocess.run([oiiotool, *patterns, "--mosaic", "4x1", "-d", "float", "-o", exr],
                           check=True, capture_output=True)
            pipeline.exr_to_image(exr, still, tools, **display)
            pipeline.exr_to_image(exr, reference, tools, **{**display, "transparent_bg": False})
            rgba = self.decode(still, "rgba")
            self.assertEqual(tuple(rgba[x * 16 * 4 + 3] for x in range(4)),
                             tuple(int(alpha * 255 + 0.5) for alpha in order))
            opaque.extend(self.decode(reference))
            fallback.extend(self.rgb_over_black(rgba))
            items.append({"image": still, "exr": exr})
        # At 25% coverage the green channel distinguishes the two transforms by 57 levels.
        self.assertEqual((opaque[32 * 3 + 1], fallback[32 * 3 + 1]), (108, 51))

        for mode, target in (("EXR", opaque), ("fallback", fallback)):
            if mode == "fallback":
                for item in items:
                    item["exr"].unlink()
            for codec, extension, _ in self.codecs:
                with self.subTest(mode=mode, codec=codec):
                    output = self.root / f"{mode}.{extension}"
                    with redirect_stdout(StringIO()) as log:
                        sequence.encode_video(items, {**job, "video_codec": codec}, output, self.ffmpeg, tools)
                    if mode == "fallback":
                        self.assertIn("for 2 of 2 frames", log.getvalue())
                    else:
                        self.assertEqual(log.getvalue(), "")
                    actual = self.decode(output)
                    self.assertEqual(len(actual), len(target))
                    differences = dict.fromkeys(coverage, 0)
                    for index, order in enumerate(orders):
                        for y in range(16):
                            for block, alpha in enumerate(order):
                                start = ((index * 16 + y) * 64 + block * 16) * 3
                                delta = max(abs(a - b) for a, b in zip(actual[start:start + 48], target[start:start + 48]))
                                differences[alpha] = max(differences[alpha], delta)
                    self.assertLessEqual(max(differences.values()), 8, f"{codec} {mode} per-block errors {differences}")
        self.assertFalse(list(self.root.glob(".silica-video-*")))

    @staticmethod
    def rgb_over_black(rgba):
        return bytes((rgba[i + c] * rgba[i + 3] + 127) // 255 for i in range(0, len(rgba), 4) for c in range(3))

    def test_lossy_webp_alpha_is_composited_in_rgb(self):
        try:
            from PIL import Image, features
        except ImportError:
            self.skipTest("Pillow unavailable")
        if not features.check("webp"):
            self.skipTest("Pillow WebP encoder unavailable")
        webp = self.root / "alpha.webp"
        row = b"".join(bytes((204, 192, 180, a)) * 16 for a in (255, 128, 64, 0))
        Image.frombytes("RGBA", (64, 16), row * 16).save(webp, quality=100)
        source = self.decode(webp, "rgba")
        self.assertEqual(source[3::4], row[3::4] * 16)
        target = self.rgb_over_black(source)
        for codec, extension, _ in self.codecs:
            with self.subTest(codec=codec):
                output = self.root / f"webp.{extension}"
                with redirect_stdout(StringIO()):
                    pipeline.encode_frames([webp], output, self.ffmpeg, 24, codec, exr_sources=[None])
                actual = self.decode(output)
                self.assertEqual(len(actual), len(target))
                self.assertLessEqual(max(abs(a - b) for a, b in zip(actual, target)), 8, f"WebP {codec} RGB byte error")

    def test_opaque_png_and_jpeg_still_match_the_pad_only_encoder(self):
        # Odd dimensions exercise the order of padding and chroma subsampling.
        w, h = 63, 15
        for index in range(2):
            rgb = bytes((n * 23 + index * 41) % 256 for n in range(w * h * 3))
            png = self.root / f"opaque{index}.png"
            pipeline.write_png8(png, rgb, w, h)
            self.run_ffmpeg("-i", png, "-pix_fmt", "yuvj444p", self.root / f"opaque{index}.jpg")
        for still in ("png", "jpg"):
            frames = [self.root / f"opaque{i}.{still}" for i in range(2)]
            for codec, extension, options in self.codecs:
                with self.subTest(still=still, codec=codec):
                    output = self.root / f"{still}.{extension}"
                    baseline = self.root / f"pad-only.{extension}"
                    self.run_ffmpeg("-framerate", "24", "-start_number", "0", "-i", self.root / f"opaque%d.{still}",
                                    "-frames:v", "2", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *options, baseline)
                    pipeline.encode_frames(frames, output, self.ffmpeg, 24, codec)
                    self.assertEqual(self.decode(output), self.decode(baseline))
