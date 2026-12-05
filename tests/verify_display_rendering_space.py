"""mayapy check for step 6: display outputs from ACEScg vs Rec.709 rendering space and Maya View Transform.

Builds two minimal scenes with four saturated unlit planes (surfaceShader: red, green, blue, grey):
1. ACEScg rendering space (Maya's default): renders PNG with Moldavite's ACES tonemap and with
   "Maya View Transform", and checks EXR metadata (oiio:ColorSpace and chromaticities).
2. Rec.709 rendering space: same planes with surfaceShader colours converted from ACEScg to
   linear Rec.709 via OCIO; renders PNG with Moldavite's ACES tonemap.

Asserts:
- Beauty EXR from the ACEScg scene carries oiio:ColorSpace == "ACEScg" and 8-float chromaticities.
- ACES-tonemap PNGs of the ACEScg and Rec.709 scenes match within 2 levels (out of 255) on all patches.
- When Arnold (kick) is available, compares the "Maya View Transform" PNG against kick's render
  through the scene's OCIO display/view transform.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "maya_scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import maya.standalone  # noqa: E402

maya.standalone.initialize(name="python")

import numpy as np  # noqa: E402
from maya import cmds  # noqa: E402

import cycles_render  # noqa: E402
import silica_maya as silica  # noqa: E402
import silica_pipeline as pipeline  # noqa: E402

# Four unlit patches in ACEScg: saturated red, green, blue (in-gamut in Rec.709 after conversion
# so the Rec.709 scene can represent the exact same colour without clipping), plus 18% grey.
# Chosen by converting Rec.709 primaries (0.75, 0.08, 0.08), (0.08, 0.75, 0.08),
# (0.08, 0.08, 0.75), (0.18, 0.18, 0.18) into ACEScg via OCIO at runtime.
REC709_PATCHES = (
    ("red", (0.75, 0.08, 0.08)),
    ("green", (0.08, 0.75, 0.08)),
    ("blue", (0.08, 0.08, 0.75)),
    ("grey", (0.18, 0.18, 0.18)),
)
PATCH_X = (-3.0, -1.0, 1.0, 3.0)
WIDTH, HEIGHT = 256, 64


def _read_png_rgb8(png_path: Path, oiiotool: str) -> np.ndarray:
    res = pipeline._oiio_texture_pixels(png_path, oiiotool)
    if res is None:
        raise RuntimeError(f"Could not read PNG pixels from {png_path}")
    w, h, raw = res
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)


def _sample_patch_medians(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w, _ = img.shape
    out = {}
    cy = h // 2
    for idx, (name, _) in enumerate(REC709_PATCHES):
        cx = int(round((idx + 0.5) * w / len(REC709_PATCHES)))
        crop = img[max(0, cy - 6):min(h, cy + 6), max(0, cx - 6):min(w, cx + 6), :]
        out[name] = np.median(crop.reshape(-1, 3), axis=0)
    return out


def _convert_rec709_to_acescg(rgb: tuple[float, float, float], ocio_config: str) -> tuple[float, float, float]:
    mat = pipeline.scene_linear_to_rec709_matrix("ACEScg", ocio_config)
    if mat is None:
        raise RuntimeError("Could not derive ACEScg <-> Rec.709 matrix from OCIO config")
    inv = pipeline._mat3_inv(mat)
    r, g, b = rgb
    return (
        inv[0][0] * r + inv[0][1] * g + inv[0][2] * b,
        inv[1][0] * r + inv[1][1] * g + inv[1][2] * b,
        inv[2][0] * r + inv[2][1] * g + inv[2][2] * b,
    )


def _build_unlit_patch_scene(patch_colors: list[tuple[str, tuple[float, float, float]]],
                             rendering_space: str) -> str:
    cmds.file(new=True, force=True)
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName=rendering_space)

    for (name, rgb), x_pos in zip(patch_colors, PATCH_X):
        plane = cmds.polyPlane(name=f"patch_{name}", width=1.9, height=2.5, sx=1, sy=1)[0]
        cmds.setAttr(f"{plane}.rotateX", 90.0)
        cmds.setAttr(f"{plane}.translate", x_pos, 0.0, 0.0, type="double3")
        shader = cmds.shadingNode("surfaceShader", asShader=True, name=f"sh_{name}")
        cmds.setAttr(f"{shader}.outColor", float(rgb[0]), float(rgb[1]), float(rgb[2]), type="double3")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"sg_{name}")
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
        cmds.sets(plane, edit=True, forceElement=sg)

    cam_tr, cam_shape = cmds.camera(name="checkCam")
    cmds.setAttr(f"{cam_shape}.orthographic", True)
    cmds.setAttr(f"{cam_shape}.orthographicWidth", 8.0)
    cmds.setAttr(f"{cam_tr}.translate", 0.0, 0.0, 10.0, type="double3")
    cmds.setAttr(f"{cam_shape}.renderable", True)
    return cam_tr


def main() -> None:
    os.environ["SILICA_OCIO"] = "1"
    oiiotool = pipeline.find_tool("oiiotool")
    assert oiiotool, "oiiotool is required for verify_display_rendering_space"

    with TemporaryDirectory(prefix="silica-verify-display-rs-") as tmp:
        root = Path(tmp)

        # 1. ACEScg scene
        cmds.file(new=True, force=True)
        cmds.colorManagementPrefs(edit=True, cmEnabled=True)
        cmds.colorManagementPrefs(edit=True, renderingSpaceName="ACEScg")
        ocio_cfg, _ = cycles_render.resolve_maya_ocio_config(cmds)
        assert ocio_cfg, "Expected an active OCIO config for ACEScg rendering space"

        acescg_patches = [(name, _convert_rec709_to_acescg(rgb, ocio_cfg)) for name, rgb in REC709_PATCHES]
        cam = _build_unlit_patch_scene(acescg_patches, "ACEScg")

        exr_ap1 = root / "acescg_aces.exr"
        silica.render_frame(
            output_exr=str(exr_ap1), width=WIDTH, height=HEIGHT, spp=4, camera=cam,
            denoise_png=False, export_aovs=False, tonemap="aces", exposure=1.0,
            write_preview=True, image_format="png", keep_exr=True, write_aov_previews=False,
        )
        png_ap1_aces = exr_ap1.with_suffix(".png")
        assert png_ap1_aces.is_file(), f"Missing {png_ap1_aces}"

        # Check EXR metadata written by silica-cycles-render.
        exr_space, exr_chrom = pipeline.read_exr_color_space(exr_ap1, oiiotool)
        print(f"ACEScg EXR metadata: oiio:ColorSpace={exr_space!r}, chromaticities={exr_chrom}")
        # OpenImageIO 3 stores the colour interop ID for a known space ("lin_ap1_scene" for ACEScg).
        assert exr_space in ("ACEScg", "lin_ap1_scene"), f"Expected ACEScg / lin_ap1_scene, got {exr_space!r}"
        assert exr_chrom is not None and len(exr_chrom) == 8, f"Expected 8-float chromaticities, got {exr_chrom!r}"

        # Render the same ACEScg scene with "Maya View Transform".
        exr_ap1_mv = root / "acescg_maya_view.exr"
        silica.render_frame(
            output_exr=str(exr_ap1_mv), width=WIDTH, height=HEIGHT, spp=4, camera=cam,
            denoise_png=False, export_aovs=False, tonemap="maya_view", exposure=1.0,
            write_preview=True, image_format="png", keep_exr=True, write_aov_previews=False,
        )
        png_ap1_mv = exr_ap1_mv.with_suffix(".png")
        assert png_ap1_mv.is_file(), f"Missing {png_ap1_mv}"

        # 2. Rec.709 rendering-space scene with equivalent linear Rec.709 colours.
        cam_709 = _build_unlit_patch_scene(list(REC709_PATCHES), "scene-linear Rec.709-sRGB")
        exr_709 = root / "rec709_aces.exr"
        silica.render_frame(
            output_exr=str(exr_709), width=WIDTH, height=HEIGHT, spp=4, camera=cam_709,
            denoise_png=False, export_aovs=False, tonemap="aces", exposure=1.0,
            write_preview=True, image_format="png", keep_exr=True, write_aov_previews=False,
        )
        png_709_aces = exr_709.with_suffix(".png")
        assert png_709_aces.is_file(), f"Missing {png_709_aces}"

        # Compare ACES-tonemap PNGs of ACEScg vs Rec.709 scenes (must match within 2 levels).
        m_ap1 = _sample_patch_medians(_read_png_rgb8(png_ap1_aces, oiiotool))
        m_709 = _sample_patch_medians(_read_png_rgb8(png_709_aces, oiiotool))
        max_diff = 0
        for name, _ in REC709_PATCHES:
            diff = int(np.max(np.abs(m_ap1[name] - m_709[name])))
            max_diff = max(max_diff, diff)
            print(f"  ACES {name:5s}: ACEScg={m_ap1[name].astype(int).tolist()}  "
                  f"Rec.709={m_709[name].astype(int).tolist()}  max_diff={diff}")
        assert max_diff <= 2, f"ACEScg vs Rec.709 ACES PNGs differed by {max_diff} levels (> 2)"

        # 3. Compare "Maya View Transform" PNG against Arnold (kick) when available.
        try:
            import arnold_reference
            kick = arnold_reference.find_kick()
        except Exception:
            kick = None
        if kick:
            cam_ap1 = _build_unlit_patch_scene(acescg_patches, "ACEScg")
            arnold_exr = arnold_reference.export_and_render_ass(
                root / "arnold_acescg", WIDTH, HEIGHT, camera=cam_ap1, spp=2,
            )
            display_ctx = cycles_render.resolve_maya_display_context(cmds, ocio_config=ocio_cfg)
            arnold_png = root / "arnold_maya_view.png"
            pipeline.exr_to_image(
                arnold_exr, arnold_png, pipeline.find_tool,
                tonemap="maya_view", exposure=1.0, image_format="png",
                **display_ctx,
            )
            m_mv = _sample_patch_medians(_read_png_rgb8(png_ap1_mv, oiiotool))
            m_arnold = _sample_patch_medians(_read_png_rgb8(arnold_png, oiiotool))
            max_arnold_diff = 0
            for name, _ in REC709_PATCHES:
                diff = int(np.max(np.abs(m_mv[name] - m_arnold[name])))
                max_arnold_diff = max(max_arnold_diff, diff)
                print(f"  MayaView {name:5s}: Moldavite={m_mv[name].astype(int).tolist()}  "
                      f"Arnold={m_arnold[name].astype(int).tolist()}  max_diff={diff}")
            assert max_arnold_diff <= 2, f"Maya View Transform differed from Arnold by {max_arnold_diff} levels (> 2)"
        else:
            print("  (Arnold kick not found; skipped kick comparison)")

    print("PASS: verify_display_rendering_space")


if __name__ == "__main__":
    main()
