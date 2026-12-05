"""Transparent and opaque stills (mayapy): straight alpha as Arnold's unpremult_alpha, opaque as MtoA's default.

Three emissive planes, colour (0.2, 0.6, 0.9), opacity 1 / 0.5 / 0.25, no background, top-down orthographic
camera, Moldavite's linear_srgb display (sRGB encoding, no tonemap). With the transparent background on, a still
holds the straight colour: RGB is the display encoding of RGB / A wherever A > 0, RGB is 0 where A is 0, and a
TIFF is tagged unassociated (ExtraSamples 2). With it off, a still is opaque and holds the display encoding of
the associated colour (the planes over black). Checked for:

- a real render_frame with the transparent background on and off (PNG);
- the kept transparent EXR converted by exr_to_image to PNG, TIFF and WebP (transparency on) and to PNG and
  JPEG (off), each through the direct oiiotool path and through the Python path (they must agree);
- the same at 4200x1400, whose float RGB is above 64 MiB (PNG and TIFF; see "Bilinen araç hataları").

Every still is decoded independently of OpenImageIO (ffmpeg; dwebp for WebP; the TIFF tag read directly) and
compared with the licensed kick render stored in tests/arnold_reference.json: MtoA's driver with
unpremult_alpha on (PNG and TIFF) and MtoA's default PNG (skip_alpha on), all with the driver's colour space
"sRGB Encoded Rec.709 (sRGB)" and dither off. Plane centres within one 8-bit level (lossy WebP and JPEG too);
every covered pixel within one level of kick's straight colour (PNG and TIFF).

  mayapy tests/verify_transparent_stills.py [--keep DIR]
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_transparent_stills.py [--keep DIR]

Skips (exit 0) when the Cycles driver is not built. Refreshing needs MtoA and kick.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arnold_reference  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
KICK = Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
TEST = Path(__file__).stem
COLOR = (0.2, 0.6, 0.9)
OPACITIES = (1.0, 0.5, 0.25)
SMALL, LARGE = (330, 110), (4200, 1400)
ARNOLD_CASES = ("png_T", "tif_T", "png_O")
DISPLAY = "sRGB Encoded Rec.709 (sRGB)"


def srgb8(values) -> list[int]:
    """8-bit sRGB encoding (piecewise) of linear values."""
    out = []
    for x in values:
        v = 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        out.append(int(min(max(v, 0.0), 1.0) * 255 + 0.5))
    return out


def build_scene(cmds):
    cmds.file(new=True, force=True)
    cam, shape = cmds.camera(orthographic=True, orthographicWidth=3.3)
    cmds.setAttr(f"{cam}.translateY", 5)
    cmds.setAttr(f"{cam}.rotateX", -90)
    for i, opacity in enumerate(OPACITIES):
        plane = cmds.polyPlane(width=1, height=1, sx=1, sy=1)[0]
        cmds.setAttr(f"{plane}.translateX", (i - 1) * 1.1)
        mesh = cmds.listRelatives(plane, shapes=True)[0]
        if cmds.attributeQuery("aiOpaque", node=mesh, exists=True):
            cmds.setAttr(f"{mesh}.aiOpaque", 0)
        shader = cmds.shadingNode("aiStandardSurface", asShader=True)
        cmds.setAttr(f"{shader}.base", 0)
        cmds.setAttr(f"{shader}.specular", 0)
        cmds.setAttr(f"{shader}.emission", 1)
        cmds.setAttr(f"{shader}.emissionColor", *COLOR, type="double3")
        cmds.setAttr(f"{shader}.opacity", opacity, opacity, opacity, type="double3")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader")
        cmds.sets(plane, edit=True, forceElement=sg)
    return cam, shape


def decode(path: Path, width: int, height: int, ffmpeg: str, dwebp: str | None) -> np.ndarray:
    if path.suffix == ".webp":
        pam = path.with_suffix(".pam")
        subprocess.run([dwebp, "-quiet", str(path), "-pam", "-o", str(pam)], check=True)
        data = pam.read_bytes()
        pixels = data[data.index(b"ENDHDR\n") + 7:]
    else:
        pixels = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                                check=True, capture_output=True).stdout
    return np.frombuffer(pixels, np.uint8).reshape(height, width, 4).astype(int)


def tiff_extra_samples(path: Path) -> list[int]:
    """TIFF tag 338 (ExtraSamples) of the first IFD, read without an image library (mayapy has none):
    1 = associated alpha, 2 = unassociated."""
    import struct

    data = path.read_bytes()
    order = {b"II": "<", b"MM": ">"}[data[:2]]
    offset, = struct.unpack_from(order + "I", data, 4)
    count, = struct.unpack_from(order + "H", data, offset)
    for index in range(count):
        tag, kind, n, value = struct.unpack_from(order + "HHI4s", data, offset + 2 + 12 * index)
        if tag == 338:
            assert kind == 3, f"ExtraSamples of type {kind}"
            raw = value if n <= 2 else data[struct.unpack(order + "I", value)[0]:][:2 * n]
            return list(struct.unpack(order + f"{n}H", raw[:2 * n]))
    return []


def centres(image: np.ndarray) -> list[list[int]]:
    """Mean RGBA of the inner 60% of each plane."""
    height, width = image.shape[:2]
    out = []
    for i in range(3):
        cx, hx = width / 2 + (i - 1) * 1.1 * width / 3.3, 0.3 * width / 3.3
        cy, hy = height / 2, 0.3 * height / 1.1
        patch = image[int(cy - hy):int(cy + hy), int(cx - hx):int(cx + hx)].reshape(-1, 4)
        out.append([int(v) for v in np.round(patch.mean(axis=0))])
    return out


def summary(image: np.ndarray) -> dict:
    covered = image[..., 3] > 0
    rgb = image[covered][:, :3]
    return {"centres": centres(image), "covered_min": [int(v) for v in rgb.min(axis=0)],
            "covered_max": [int(v) for v in rgb.max(axis=0)]}


def refresh_arnold(cmds, shape, root: Path, size, ffmpeg) -> dict:
    import mtoa.core

    mtoa.core.createOptions()
    arnold_reference.disable_autotx(cmds)
    cmds.setAttr("defaultResolution.width", size[0])
    cmds.setAttr("defaultResolution.height", size[1])
    cmds.setAttr("defaultResolution.deviceAspectRatio", size[0] / size[1])
    cmds.setAttr("defaultArnoldRenderOptions.AASamples", 4)
    driver = "defaultArnoldDriver"
    settings = {"png_T": ("png", {"pngSkipAlpha": 0, "pngUnpremultAlpha": 1}),
                "tif_T": ("tif", {"skipAlpha": 0, "unpremultAlpha": 1}),
                "png_O": ("png", {})}
    cases = {}
    for case in ARNOLD_CASES:
        fmt, values = settings[case]
        cmds.setAttr(f"{driver}.aiTranslator", fmt, type="string")
        saved = {attr: cmds.getAttr(f"{driver}.{attr}") for attr in values}
        for attr, value in values.items():
            cmds.setAttr(f"{driver}.{attr}", value)
        stem = root / f"arnold_{case}_{size[0]}"
        cmds.setAttr("defaultRenderGlobals.imageFilePrefix", str(stem), type="string")
        ass = stem.with_suffix(".ass")
        cmds.arnoldExportAss(filename=str(ass), camera=shape, mask=arnold_reference.EXPORT_MASK, asciiAss=True)
        text = re.sub(r'(?m)^ input "defaultArnoldDenoiser"\n', "", ass.read_text())
        # MtoA writes the driver's colour space as "" (raw: kick then stores linear values); set the display
        # encoding Moldavite's linear_srgb uses, and no dither.
        def display_driver(match):
            body = re.sub(r'(?m)^ (?:color_space|dither) .*\n', "", match.group(2))
            return f'{match.group(1)} color_space "{DISPLAY}"\n dither off\n{body}'

        text, count = re.subn(r"(?ms)^(driver_(?:png|tiff)\n\{\n)(.*?^\}\n)", display_driver, text)
        assert count == 1, f"no PNG/TIFF driver in {ass}"
        ass.write_text(text)
        arnold_reference.run_kick([str(KICK), "-i", str(ass), "-dw", "-dp", "-v", "2", "-nostdin"],
                                  stem.with_suffix(".kick.log"), root)
        for attr, value in saved.items():
            cmds.setAttr(f"{driver}.{attr}", value)
        image_path = stem.with_suffix(".tif" if fmt == "tif" else ".png")
        cases[f"{case}_{size[0]}"] = summary(decode(image_path, *size, ffmpeg, None))
        # Guard the reference itself: kick's plane centres must be the sRGB encoding of the straight colour
        # (transparent) or of the colour over black (opaque), or the export settings above did not take.
        expected = [[*srgb8([c * (1 if case.endswith("_T") else a) for c in COLOR]),
                     round(a * 255) if case.endswith("_T") else 255] for a in OPACITIES]
        got = cases[f"{case}_{size[0]}"]["centres"]
        if max(abs(x - y) for g, e in zip(got, expected) for x, y in zip(g, e)) > 1:
            raise RuntimeError(f"kick {case} at {size}: plane centres {got}, expected {expected}; not stored")
        if fmt == "tif":
            cases[f"{case}_{size[0]}"]["extra_samples"] = tiff_extra_samples(image_path)
    return cases


def verify(root: Path) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    if cycles_render.find_install() is None:
        print("SKIP Transparent stills: silica-cycles-render is not built")
        return
    ffmpeg = silica._find_tool("ffmpeg") or shutil.which("ffmpeg")
    dwebp = shutil.which("dwebp") or ("/opt/homebrew/bin/dwebp" if Path("/opt/homebrew/bin/dwebp").is_file() else None)
    assert ffmpeg, "ffmpeg not found (independent decoder)"
    refresh = arnold_reference.refresh_requested()
    required = [f"{case}_{w}" for w, _ in (SMALL, LARGE) for case in ARNOLD_CASES]
    reference = {} if refresh else arnold_reference.load(TEST, required_cases=required)
    for plugin in ("mayaUsdPlugin", "mtoa"):
        try:
            cmds.loadPlugin(plugin, quiet=True)
        except RuntimeError:
            if plugin == "mayaUsdPlugin" or refresh:
                raise
    cam, shape = build_scene(cmds)
    # After File > New: kick then renders in Cycles' linear Rec.709, as Moldavite does.
    arnold_reference.use_reference_rendering_space(cmds)
    if refresh:
        for size in (SMALL, LARGE):
            reference.update(refresh_arnold(cmds, shape, root, size, ffmpeg))

    pipeline = silica.pipeline
    globals_node = silica.ensure_globals_node()
    failures, report = [], {}

    def check(label, image, ref, *, transparent, exact_coverage):
        got = summary(image)
        centre = max(abs(a - b) for g, r in zip(got["centres"], ref["centres"]) for a, b in zip(g, r))
        entry = {"centre_vs_arnold": centre}
        bad = centre > 1
        if transparent:
            under_zero = image[image[..., 3] == 0][:, :3]
            entry["rgb_under_alpha0"] = int(under_zero.max()) if under_zero.size else 0
            if exact_coverage:
                low = [a - b for a, b in zip(ref["covered_min"], got["covered_min"])]
                high = [b - a for a, b in zip(ref["covered_max"], got["covered_max"])]
                entry["covered_vs_arnold"] = max(*low, *high, 0)
                bad |= entry["covered_vs_arnold"] > 1 or entry["rgb_under_alpha0"] != 0
        else:
            entry["min_alpha"] = int(image[..., 3].min())
            bad |= entry["min_alpha"] != 255
        report[label] = entry
        if bad:
            failures.append(f"{label}: {entry} (Moldavite {got['centres']} vs Arnold {ref['centres']})")

    for width, height in (SMALL, LARGE):
        exrs = {}
        for tag, transparent in (("T", True), ("O", False)):
            cmds.setAttr(f"{globals_node}.transparentBackground", transparent)
            exr = Path(silica.render_frame(str(root / f"silica_{tag}_{width}.exr"), width=width, height=height,
                                           spp=16, camera=cam, adaptive=False, denoise_png=False,
                                           export_aovs=False, tonemap="linear_srgb", image_format="png",
                                           keep_exr=True))
            exrs[tag] = exr
            png = exr.with_suffix(".png")
            ref = reference[f"png_{tag}_{width}"]
            check(f"render_frame {tag} png {width}", decode(png, width, height, ffmpeg, dwebp), ref,
                  transparent=transparent, exact_coverage=True)
        large = width == LARGE[0]
        conversions = (("T", True, ("png", "tiff") if large else ("png", "tiff", "webp")),
                       ("O", False, ("png",) if large else ("png", "jpg")))
        for tag, transparent, formats in conversions:
            for fmt in formats:
                if fmt == "webp" and not dwebp:
                    print("NOTE Transparent stills: dwebp not found, WebP not decoded")
                    continue
                images = {}
                for way in ("direct", "python"):
                    target = root / f"conv_{tag}_{way}_{width}.{fmt}"
                    settings = dict(tonemap="linear_srgb", exposure=1.0, gamma=2.2, image_format=fmt,
                                    image_quality=90, transparent_bg=transparent)
                    if way == "direct":
                        patch = mock.patch.object(pipeline, "read_exr_pixels",
                                                  side_effect=AssertionError("direct path fell back"))
                    else:
                        patch = mock.patch.object(pipeline, "_write_exr_display", return_value=False)
                    with patch:
                        pipeline.exr_to_image(exrs["T"], target, silica._find_tool, **settings)
                    images[way] = image = decode(target, width, height, ffmpeg, dwebp)
                    ref = reference[f"png_{tag}_{width}"]
                    check(f"{way} {tag} {fmt} {width}", image, ref, transparent=transparent,
                          exact_coverage=fmt in ("png", "tiff"))
                    if fmt == "tiff" and (extra := tiff_extra_samples(target)) != [2]:
                        failures.append(f"{target.name}: TIFF ExtraSamples {extra}, expected [2] (unassociated)")
                delta = int(np.abs(images["direct"] - images["python"]).max())
                report[f"direct vs python {tag} {fmt} {width}"] = delta
                if delta > 1:
                    failures.append(f"direct vs Python {tag} {fmt} {width}: {delta} levels")
        for case in ("tif_T",):
            if reference[f"{case}_{width}"].get("extra_samples") != [2]:
                failures.append(f"Arnold {case}_{width}: ExtraSamples {reference[f'{case}_{width}'].get('extra_samples')}")
    if refresh:
        meta = arnold_reference.refresh_metadata(TEST, KICK, cmds, date.today().isoformat())
        arnold_reference.store(TEST, reference, {**meta, "display": DISPLAY, "aa": 4})
    if failures:
        print("FAIL Transparent stills:\n  " + "\n  ".join(failures))
        print(json.dumps(report, indent=1))
        sys.exit(1)
    print("PASS Transparent stills " + json.dumps(report))


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-transparent-stills-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
