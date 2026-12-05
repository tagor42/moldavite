"""Denoised EXR and light-group recombination test (mayapy + Cycles).

1. Single frame with denoise, AOVs, light groups and multilayer EXR:
   - the OIDN result is written as <name>.denoised.exr (RGBA, same alpha as the raw beauty)
     and is closer to a 256 spp reference than the raw 16 spp beauty;
   - light groups + the rest layer add back to the beauty (an unlabelled fill light lives in
     the rest layer), and mix_light_groups_np with unit gains returns the beauty;
   - the multilayer EXR carries "denoised" and "lightgroups_rest" layers.
2. "EXR Only" output still writes the denoised EXR.
3. Synchronous sequence: denoised EXR and rest layer are produced, a second submission reuses
   the frame, and a Denoise Mix change re-denoises without re-rendering the beauty.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np



def read_channels(oiiotool: str, exr: Path, channels: str) -> np.ndarray:
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(exr, oiiotool, channels.split(",")).astype(np.float64)


def rel_rmse(image: np.ndarray, reference: np.ndarray) -> float:
    """Linear relative RMSE with both images clipped at the reference's 99.9th percentile,
    so a handful of very bright pixels cannot dominate the score."""
    clip = float(np.percentile(reference, 99.9))
    a, b = np.minimum(image, clip), np.minimum(reference, clip)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def build_scene(silica, cmds) -> str:
    cmds.polySphere(name="Hero", radius=1.0)
    floor = cmds.polyPlane(name="Floor", width=8, height=8)[0]
    cmds.move(0, -1, 0, floor)
    key = cmds.shadingNode("areaLight", asLight=True, name="KeyL")  # soft shadows -> real noise
    key_tr = (cmds.listRelatives(key, parent=True) or [key])[0]
    cmds.setAttr(f"{key_tr}.intensity" if cmds.objExists(f"{key_tr}.intensity") else f"{key}.intensity", 12.0)
    cmds.move(2.5, 4.0, 3.0, key_tr)
    cmds.rotate(-50, 35, 0, key_tr)
    cmds.scale(1.5, 1.5, 1.5, key_tr)
    cmds.select(key_tr, replace=True)
    silica.assign_light_group("key")
    rim = cmds.pointLight(name="RimL", intensity=6.0)
    rim_tr = cmds.listRelatives(rim, parent=True)[0]
    cmds.move(-6.0, 5.0, -3.0, rim_tr)  # outside the frame
    cmds.select(rim_tr, replace=True)
    silica.assign_light_group("rim")
    fill = cmds.pointLight(name="FillL", intensity=4.0)  # deliberately left without a group
    cmds.move(4.0, 3.0, 9.0, cmds.listRelatives(fill, parent=True)[0])  # behind the camera
    cam, _ = cmds.camera(name="DenCam", focalLength=40.0)
    cmds.move(0, 1.0, 7.5, cam)
    cmds.rotate(-8, 0, 0, cam)
    cmds.select(clear=True)
    return cam


def verify(root: Path) -> None:
    from maya import cmds
    import silica_maya as silica
    import silica_pipeline as pipeline

    cam = build_scene(silica, cmds)
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.exportLightGroups", True)
    cmds.setAttr(f"{g}.exportAovs", True)
    cmds.setAttr(f"{g}.aovAlbedo", True)
    cmds.setAttr(f"{g}.aovNormal", True)
    cmds.setAttr(f"{g}.aovDepth", False)
    cmds.setAttr(f"{g}.aovCryptomatte", False)
    cmds.setAttr(f"{g}.multilayerExr", True)
    cmds.setAttr(f"{g}.enableDenoise", True)
    cmds.setAttr(f"{g}.denoiseMix", 100)
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool is required"
    mode = os.environ.get("SILICA_TEST_EXEC_MODE", "metal")
    common = dict(width=320, height=180, camera=cam, adaptive=False, exec_mode=mode)

    # 1. Single frame: denoise + light groups + multilayer (4 spp so noise dominates the error)
    out = root / "single" / "shot.exr"
    silica.render_frame(str(out), spp=4, denoise_png=True, export_aovs=True, keep_exr=True, **common)
    state = dict(silica._LAST_RENDER_STATE)
    denoised = pipeline.denoised_exr_path(out)
    assert state["denoised_exr"] == str(denoised) and denoised.is_file(), state
    raw = read_channels(oiiotool, out, "R,G,B")
    den = read_channels(oiiotool, denoised, "R,G,B")
    assert raw.shape == den.shape
    assert np.array_equal(read_channels(oiiotool, out, "A"), read_channels(oiiotool, denoised, "A")), "alpha changed"

    ref_exr = root / "reference" / "ref.exr"
    silica.render_frame(str(ref_exr), spp=1024, denoise_png=False, export_aovs=False, keep_exr=True,
                   image_format="exr", **common)
    ref = read_channels(oiiotool, ref_exr, "R,G,B")
    raw_err, den_err = rel_rmse(raw, ref), rel_rmse(den, ref)
    assert den_err < 0.85 * raw_err, f"denoised EXR is not closer to the reference: raw={raw_err:.4f} den={den_err:.4f}"

    groups = {name: read_channels(oiiotool, Path(path), "0,1,2") for name, path in state["light_group_paths"].items()}
    assert set(groups) == {"key", "rim"}, groups.keys()
    rest_path = Path(state["light_group_rest"])
    assert rest_path.is_file(), state
    rest = read_channels(oiiotool, rest_path, "R,G,B")
    recombined = sum(groups.values()) + rest
    recombine_err = float((np.abs(recombined - raw) / np.maximum(1.0, np.abs(raw))).max())
    assert recombine_err <= 1e-5, f"groups + rest != beauty (max relative error {recombine_err})"
    assert float(raw.max()) < 1e3, f"a light is visible in the test frame (max {raw.max()})"
    rest_share = float(rest.mean() / raw.mean())
    assert rest_share > 0.05, f"rest layer should hold the unlabelled fill light, share={rest_share:.3f}"
    assert np.array_equal(pipeline.mix_light_groups_np(raw, groups, {}), raw.astype(np.float32))
    no_key = pipeline.mix_light_groups_np(raw, groups, {"key": 0.0})
    assert np.allclose(no_key, raw - groups["key"], atol=1e-5)

    info = subprocess.check_output([oiiotool, "--info", "-v", "-a", str(out.with_name("shot.multilayer.exr"))],
                                   text=True)
    assert '"denoised"' in info and f'"{pipeline.LIGHT_GROUP_REST}"' in info, info[:600]

    # 2. EXR Only still writes the denoised EXR
    exr_only = root / "exronly" / "shot.exr"
    silica.render_frame(str(exr_only), spp=16, denoise_png=True, export_aovs=True, image_format="exr", **common)
    assert pipeline.denoised_exr_path(exr_only).is_file(), "EXR Only output skipped the denoised EXR"

    # 3. Sequence: produce, reuse, then change the Cycles denoise mix, then reuse
    seq_dir = root / "seq"
    seq_args = dict(output_dir=str(seq_dir), name="seq", start_frame=1, end_frame=1, spp=16, denoise=True,
                    make_video=False, show_progress=False, export_aovs=True, keep_exr=True, image_format="png",
                    width=320, height=180, camera=cam, adaptive=False, exec_mode=mode)
    first = silica.render_sequence(**seq_args)
    assert first["frames_rendered_now"] == 1, first
    beauty = next(p for p in seq_dir.glob("seq*.exr") if ".denoised" not in p.name and ".multilayer" not in p.name)
    seq_denoised = pipeline.denoised_exr_path(beauty)
    seq_rest = pipeline.light_group_rest_path(seq_dir / "aovs", beauty.stem)
    assert seq_denoised.is_file() and seq_rest.is_file(), list(seq_dir.rglob("*"))
    second = silica.render_sequence(**seq_args)
    assert second["frames_skipped_resume"] == 1, f"frame was not reused: {second}"
    beauty_stamp = beauty.stat().st_mtime_ns
    before = read_channels(oiiotool, seq_denoised, "R,G,B")
    cmds.setAttr(f"{g}.denoiseMix", 50)
    silica.render_sequence(**seq_args)
    assert beauty.stat().st_mtime_ns != beauty_stamp, "Denoise Mix did not rerun Cycles"
    after = read_channels(oiiotool, seq_denoised, "R,G,B")
    assert not np.array_equal(before, after), "Denoise Mix change did not update the denoised EXR"
    third = silica.render_sequence(**seq_args)
    assert third["frames_skipped_resume"] == 1, f"frame was not reused after re-denoise: {third}"

    # Switching denoise off removes the stale denoised EXR and multilayer layer.
    without_denoise = silica.render_sequence(**dict(seq_args, denoise=False))
    assert without_denoise["frames_rendered_now"] == 1, without_denoise
    assert not seq_denoised.exists(), "stale denoised EXR was left next to a non-denoised frame"
    seq_multilayer = beauty.with_name(f"{beauty.stem}.multilayer.exr")
    if seq_multilayer.exists():
        layers = subprocess.check_output([oiiotool, "--info", "-v", "-a", str(seq_multilayer)], text=True)
        assert '"denoised"' not in layers, "multilayer kept the stale denoised layer"
    fourth = silica.render_sequence(**dict(seq_args, denoise=False))
    assert fourth["frames_skipped_resume"] == 1, f"frame was not reused after denoise was switched off: {fourth}"

    print(f"PASS denoise + light groups (raw err {raw_err:.4f} -> denoised {den_err:.4f}; "
          f"recombine max err {recombine_err:.2e}; rest share {rest_share:.2f})")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-denoise-lg-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
