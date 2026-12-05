"""Ground-truth benchmark and verification for final-frame & sequence MetalFX vs OIDN denoising.

Renders a converged undenoised reference (default 1024 spp, configurable via --ref-spp) for the
still and each sequence frame, then compares MAE against that reference for:
  - noisy (default 16 spp, no denoiser)
  - OIDN (reported alongside without gating on it)
  - MetalFX (must be closer to the converged reference than the noisy image when MetalFX runs)

Run inside mayapy:
  mayapy tests/verify_final_metalfx.py [--device CPU|METAL]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "maya_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _shift_image_bilinear(img, dx: float, dy: float):
    import numpy as np

    h, w, _ = img.shape
    ys = np.clip(np.arange(h, dtype=np.float32) + dy, 0.0, h - 1.0001)
    xs = np.clip(np.arange(w, dtype=np.float32) + dx, 0.0, w - 1.0001)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _blur_1px(img):
    import numpy as np

    k = np.array([0.06136, 0.24477, 0.38774, 0.24477, 0.06136], dtype=np.float32)
    pad_x = np.pad(img, ((0, 0), (2, 2), (0, 0)), mode="edge")
    tmp = sum(k[i] * pad_x[:, i:i + img.shape[1], :] for i in range(5))
    pad_y = np.pad(tmp, ((2, 2), (0, 0), (0, 0)), mode="edge")
    return sum(k[i] * pad_y[i:i + img.shape[0], :, :] for i in range(5))


def _diagnose_vs_ref(img, ref) -> dict:
    import numpy as np

    diff = img - ref
    bias_rgb = [round(float(v), 6) for v in diff.mean(axis=(0, 1))]
    shifts = ((0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5), (-0.5, -0.5), (0.5, 0.5))
    best_shift = (0.0, 0.0)
    best_mae = float(np.mean(np.abs(diff)))
    for dx, dy in shifts[1:]:
        m = float(np.mean(np.abs(img - _shift_image_bilinear(ref, dx, dy))))
        if m < best_mae:
            best_mae = m
            best_shift = (dx, dy)
    blur_ref = _blur_1px(ref)
    blur_img = _blur_1px(img)

    # Split bias & gain ratio by reference luminance bucket to distinguish
    # uniform exposure/gain loss from highlight-only clamping or dark-level bias.
    ref_luma = 0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2]
    img_luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    bucket_specs = (
        ("bg", ref_luma < 1e-4),
        ("dark", (ref_luma >= 1e-4) & (ref_luma < 0.1)),
        ("mid", (ref_luma >= 0.1) & (ref_luma < 0.5)),
        ("high", ref_luma >= 0.5),
    )
    buckets: dict[str, dict] = {}
    for name, mask in bucket_specs:
        n = int(np.count_nonzero(mask))
        if n == 0:
            buckets[name] = {"n": 0, "mae": 0.0, "bias": 0.0, "ratio": None}
            continue
        b_diff = diff[mask]
        b_ref_l = float(np.mean(ref_luma[mask]))
        b_img_l = float(np.mean(img_luma[mask]))
        buckets[name] = {
            "n": n,
            "mae": round(float(np.mean(np.abs(b_diff))), 6),
            "bias": round(float(np.mean(b_diff)), 6),
            "ratio": round(b_img_l / b_ref_l, 4) if b_ref_l > 1e-6 else None,
        }

    return {
        "mean_bias_rgb": bias_rgb,
        "mean_bias": round(float(diff.mean()), 6),
        "best_shift": best_shift,
        "best_shift_mae": round(best_mae, 6),
        "mae_vs_blur1px_ref": round(float(np.mean(np.abs(img - blur_ref))), 6),
        "mae_blur1px_both": round(float(np.mean(np.abs(blur_img - blur_ref))), 6),
        "buckets": buckets,
    }


def _format_buckets(buckets: dict[str, dict]) -> str:
    parts = []
    for name in ("bg", "dark", "mid", "high"):
        b = buckets.get(name, {})
        n = b.get("n", 0)
        if n == 0:
            parts.append(f"{name}(n=0)")
            continue
        ratio = b.get("ratio")
        r_str = f" ratio={ratio:.4f}" if ratio is not None else ""
        parts.append(f"{name}(n={n} bias={b['bias']:+.6f} mae={b['mae']:.6f}{r_str})")
    return " | ".join(parts)


def _read_denoiser_tag(oiiotool: str, exr_path: Path) -> str:
    out = subprocess.run(
        [oiiotool, "--info", "-v", str(exr_path)],
        capture_output=True, text=True, check=True,
    ).stdout
    for line in out.splitlines():
        if "silica:denoiser" in line:
            return line.split(":", 2)[-1].strip().strip('"')
    return ""


def _build_scene(cmds) -> str:
    cmds.file(new=True, force=True)
    cmds.polyPlane(name="ground", w=12, h=12, sx=1, sy=1)
    s1 = cmds.polySphere(name="diffuse_ball", r=1.0)[0]
    cmds.setAttr(f"{s1}.translate", -1.2, 1.0, 0.0, type="double3")
    s2 = cmds.polySphere(name="metal_ball", r=1.0)[0]
    cmds.setAttr(f"{s2}.translate", 1.2, 1.0, 0.0, type="double3")
    cmds.setKeyframe(s1, attribute="translateX", t=1, value=-1.2)
    cmds.setKeyframe(s1, attribute="translateX", t=3, value=-0.4)

    sh1 = cmds.shadingNode("openPBRSurface", asShader=True, name="red_mat")
    cmds.setAttr(f"{sh1}.baseColor", 0.7, 0.15, 0.12, type="double3")
    cmds.setAttr(f"{sh1}.specularRoughness", 0.5)
    sg1 = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="red_sg")
    cmds.connectAttr(f"{sh1}.outColor", f"{sg1}.surfaceShader", force=True)
    cmds.sets(s1, e=True, forceElement=sg1)

    sh2 = cmds.shadingNode("openPBRSurface", asShader=True, name="metal_mat")
    cmds.setAttr(f"{sh2}.baseColor", 0.85, 0.72, 0.45, type="double3")
    cmds.setAttr(f"{sh2}.baseMetalness", 1.0)
    cmds.setAttr(f"{sh2}.specularRoughness", 0.2)
    sg2 = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="metal_sg")
    cmds.connectAttr(f"{sh2}.outColor", f"{sg2}.surfaceShader", force=True)
    cmds.sets(s2, e=True, forceElement=sg2)

    lt = cmds.shadingNode("areaLight", asLight=True, name="key_light")
    ls = cmds.listRelatives(lt, shapes=True)[0]
    cmds.setAttr(f"{lt}.translate", 3.0, 4.5, 4.0, type="double3")
    cmds.setAttr(f"{lt}.rotate", -40.0, 35.0, 0.0, type="double3")
    cmds.setAttr(f"{lt}.scale", 2.5, 2.5, 2.5, type="double3")
    cmds.setAttr(f"{ls}.intensity", 35.0)
    fill = cmds.directionalLight(name="fill_light", intensity=0.6)
    fill_tr = cmds.listRelatives(fill, parent=True)[0]
    cmds.setAttr(f"{fill_tr}.rotate", -25.0, -55.0, 0.0, type="double3")

    cam_tr, _cam_sh = cmds.camera(name="bench_cam")
    cmds.setAttr(f"{cam_tr}.translate", 0.0, 2.2, 7.5, type="double3")
    cmds.setAttr(f"{cam_tr}.rotate", -12.0, 0.0, 0.0, type="double3")
    return cam_tr


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare noisy, OIDN, and MetalFX against a converged high-spp reference."
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--ref-spp", type=int, default=1024,
                        help="Converged undenoised reference sample count (default: 1024).")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--device", choices=("CPU", "METAL"), default="METAL",
                        help="Render device (CPU skips MetalFX checks; use METAL on real GPU).")
    parser.add_argument("--require-metalfx", action="store_true",
                        help="Fail if MetalFX falls back to OIDN or does not beat noisy vs reference.")
    args = parser.parse_args()

    import maya.standalone
    maya.standalone.initialize("python")
    try:
        import maya.cmds as cmds
        import numpy as np
        import silica_maya
        import silica_pipeline as pipeline

        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        try:
            cmds.loadPlugin("mtoa", quiet=True)
        except Exception:
            pass

        cam_tr = _build_scene(cmds)
        g = silica_maya.ensure_globals_node()
        if silica_maya.read_render_settings()["final_denoiser"] != "oidn":
            print("FAIL: OIDN must be the default final_denoiser", flush=True)
            os._exit(1)
        cmds.setAttr(f"{g}.adaptiveSampling", False)
        exec_mode = "cpu" if args.device == "CPU" else "metal"
        cmds.setAttr(f"{g}.executionMode", 1 if exec_mode == "cpu" else 0)
        oiiotool = pipeline.find_tool("oiiotool")

        failures: list[str] = []
        with tempfile.TemporaryDirectory(prefix="silica_mfx_verify_") as tmp:
            tmp_p = Path(tmp)
            cmds.currentTime(1, edit=True)

            # Still: Converged high-spp undenoised reference
            cmds.setAttr(f"{g}.enableDenoise", False)
            t0 = time.perf_counter()
            still_ref = silica_maya.render_frame(
                output_exr=str(tmp_p / "still_ref.exr"),
                width=args.width, height=args.height, spp=args.ref_spp,
                camera=cam_tr, denoise_png=False, write_preview=False,
                exec_mode=exec_mode,
            )
            dt_still_ref = time.perf_counter() - t0
            st_ref = dict(silica_maya._LAST_RENDER_STATE.get("cycles", {}).get("stats", {}))

            # Still: Noisy (spp, no denoiser)
            cmds.setAttr(f"{g}.enableDenoise", False)
            t0 = time.perf_counter()
            still_noisy = silica_maya.render_frame(
                output_exr=str(tmp_p / "still_noisy.exr"),
                width=args.width, height=args.height, spp=args.spp,
                camera=cam_tr, denoise_png=False, write_preview=False,
                exec_mode=exec_mode,
            )
            dt_still_noisy = time.perf_counter() - t0
            st_noisy = dict(silica_maya._LAST_RENDER_STATE.get("cycles", {}).get("stats", {}))

            # Still: OIDN
            cmds.setAttr(f"{g}.enableDenoise", True)
            cmds.setAttr(f"{g}.finalDenoiser", 0)
            t0 = time.perf_counter()
            still_oidn = silica_maya.render_frame(
                output_exr=str(tmp_p / "still_oidn.exr"),
                width=args.width, height=args.height, spp=args.spp,
                camera=cam_tr, denoise_png=True, write_preview=False,
                exec_mode=exec_mode,
            )
            dt_still_oidn = time.perf_counter() - t0
            st_oidn = dict(silica_maya._LAST_RENDER_STATE.get("cycles", {}).get("stats", {}))

            # Still: MetalFX (skipped on --device CPU)
            skip_metalfx = args.device == "CPU"
            still_mfx = None
            dt_still_mfx = 0.0
            st_mfx: dict = {}
            mfx_log = ""
            if not skip_metalfx:
                cmds.setAttr(f"{g}.finalDenoiser", 1)
                if silica_maya.read_render_settings()["final_denoiser"] != "metalfx":
                    failures.append("finalDenoiser=1 did not select metalfx")
                t0 = time.perf_counter()
                still_mfx = silica_maya.render_frame(
                    output_exr=str(tmp_p / "still_mfx.exr"),
                    width=args.width, height=args.height, spp=args.spp,
                    camera=cam_tr, denoise_png=True, write_preview=False,
                    exec_mode=exec_mode,
                )
                dt_still_mfx = time.perf_counter() - t0
                st_mfx = dict(silica_maya._LAST_RENDER_STATE.get("cycles", {}).get("stats", {}))
                mfx_log = str(silica_maya._LAST_RENDER_STATE.get("cycles", {}).get("stderr", "") or "")

            img_ref = pipeline.read_exr_pixels(still_ref, oiiotool)
            img_noisy = pipeline.read_exr_pixels(still_noisy, oiiotool)
            den_oidn = pipeline.denoised_exr_path(still_oidn)
            tag_oidn = _read_denoiser_tag(oiiotool, den_oidn)
            img_oidn = pipeline.read_exr_pixels(den_oidn, oiiotool)

            if not (float(img_ref.max()) > 0.1 and float(img_ref.mean()) > 0.01):
                failures.append(
                    f"benchmark scene rendered black (min={img_ref.min():.4f}, max={img_ref.max():.4f}, mean={img_ref.mean():.4f})"
                )

            still_noisy_vs_ref = float(np.mean(np.abs(img_noisy - img_ref)))
            still_oidn_vs_ref = float(np.mean(np.abs(img_oidn - img_ref)))
            denoise_oidn_s = float(st_oidn.get("phases", {}).get("denoise", 0.0) or 0.0)

            print(f"STILL Ref({args.ref_spp}spp): wall={dt_still_ref:.2f}s render={st_ref.get('seconds', 0):.3f}s "
                  f"device={st_ref.get('device', '')}", flush=True)
            print(f"STILL Noisy({args.spp}spp): wall={dt_still_noisy:.2f}s render={st_noisy.get('seconds', 0):.3f}s "
                  f"device={st_noisy.get('device', '')} MAE_vs_ref={still_noisy_vs_ref:.6f}", flush=True)
            oidn_diag = _diagnose_vs_ref(img_oidn, img_ref)
            print(f"STILL OIDN       : wall={dt_still_oidn:.2f}s render={st_oidn.get('seconds', 0):.3f}s "
                  f"denoise={denoise_oidn_s:.3f}s device={st_oidn.get('device', '')} tag={tag_oidn} "
                  f"MAE_vs_ref={still_oidn_vs_ref:.6f} bias={oidn_diag['mean_bias']:+.6f} "
                  f"shift={oidn_diag['best_shift']}@{oidn_diag['best_shift_mae']:.6f} "
                  f"blur1px={oidn_diag['mae_vs_blur1px_ref']:.6f}/{oidn_diag['mae_blur1px_both']:.6f}", flush=True)
            print(f"STILL OIDN buckets: {_format_buckets(oidn_diag['buckets'])}", flush=True)

            tag_mfx = ""
            denoise_mfx_s = 0.0
            still_mfx_vs_ref = None
            if not skip_metalfx and still_mfx is not None:
                den_mfx = pipeline.denoised_exr_path(still_mfx)
                tag_mfx = _read_denoiser_tag(oiiotool, den_mfx)
                img_mfx = pipeline.read_exr_pixels(den_mfx, oiiotool)
                still_mfx_vs_ref = float(np.mean(np.abs(img_mfx - img_ref)))
                still_mfx_vs_oidn = float(np.mean(np.abs(img_mfx - img_oidn)))
                mfx_diag = _diagnose_vs_ref(img_mfx, img_ref)
                denoise_mfx_s = float(st_mfx.get("phases", {}).get("denoise", 0.0) or 0.0)
                print(f"STILL MetalFX    : wall={dt_still_mfx:.2f}s render={st_mfx.get('seconds', 0):.3f}s "
                      f"denoise={denoise_mfx_s:.3f}s device={st_mfx.get('device', '')} tag={tag_mfx} "
                      f"MAE_vs_ref={still_mfx_vs_ref:.6f} MAE_vs_OIDN={still_mfx_vs_oidn:.6f}", flush=True)
                print(f"STILL MetalFX diag: bias_rgb={mfx_diag['mean_bias_rgb']} bias={mfx_diag['mean_bias']:+.6f} "
                      f"best_shift={mfx_diag['best_shift']}@{mfx_diag['best_shift_mae']:.6f} "
                      f"blur1px_ref={mfx_diag['mae_vs_blur1px_ref']:.6f} blur1px_both={mfx_diag['mae_blur1px_both']:.6f} "
                      f"jitter_scale={os.environ.get('SILICA_METALFX_JITTER_SCALE', 'default')} "
                      f"auto_exp={os.environ.get('SILICA_METALFX_AUTO_EXPOSURE', '0')} "
                      f"pre_exp={os.environ.get('SILICA_METALFX_PRE_EXPOSURE', '1.0')} "
                      f"normal_space={os.environ.get('SILICA_METALFX_NORMAL_SPACE', 'world')} "
                      f"tonemap={os.environ.get('SILICA_METALFX_TONEMAP', '1')} "
                      f"final_mode={os.environ.get('SILICA_METALFX_FINAL_MODE', 'final_only')} "
                      f"roundtrip={os.environ.get('SILICA_METALFX_ROUNDTRIP', '0')}", flush=True)
                print(f"STILL MetalFX buckets: {_format_buckets(mfx_diag['buckets'])}", flush=True)
                if mfx_log.strip():
                    print(f"MetalFX driver log: {mfx_log.strip()}", flush=True)
            else:
                print("STILL MetalFX    : skipped (--device CPU)", flush=True)

            # Sequence: Converged reference, Noisy, OIDN, MetalFX
            cmds.setAttr(f"{g}.enableDenoise", False)
            t0 = time.perf_counter()
            seq_ref = silica_maya.render_sequence(
                str(tmp_p / "seq_ref"), name="anim", start_frame=1, end_frame=args.frames,
                width=args.width, height=args.height, spp=args.ref_spp,
                denoise=False, adaptive=False, skip_existing=False, make_video=False,
                camera=cam_tr, show_progress=False, exec_mode=exec_mode,
            )
            dt_seq_ref = time.perf_counter() - t0

            t0 = time.perf_counter()
            seq_noisy = silica_maya.render_sequence(
                str(tmp_p / "seq_noisy"), name="anim", start_frame=1, end_frame=args.frames,
                width=args.width, height=args.height, spp=args.spp,
                denoise=False, adaptive=False, skip_existing=False, make_video=False,
                camera=cam_tr, show_progress=False, exec_mode=exec_mode,
            )
            dt_seq_noisy = time.perf_counter() - t0

            cmds.setAttr(f"{g}.enableDenoise", True)
            cmds.setAttr(f"{g}.finalDenoiser", 0)
            t0 = time.perf_counter()
            seq_oidn = silica_maya.render_sequence(
                str(tmp_p / "seq_oidn"), name="anim", start_frame=1, end_frame=args.frames,
                width=args.width, height=args.height, spp=args.spp,
                denoise=True, adaptive=False, skip_existing=False, make_video=False,
                camera=cam_tr, show_progress=False, exec_mode=exec_mode,
            )
            dt_seq_oidn = time.perf_counter() - t0

            seq_mfx = None
            dt_seq_mfx = 0.0
            tag_seq_mfx = ""
            if not skip_metalfx:
                cmds.setAttr(f"{g}.finalDenoiser", 1)
                t0 = time.perf_counter()
                seq_mfx = silica_maya.render_sequence(
                    str(tmp_p / "seq_mfx"), name="anim", start_frame=1, end_frame=args.frames,
                    width=args.width, height=args.height, spp=args.spp,
                    denoise=True, adaptive=False, skip_existing=False, make_video=False,
                    camera=cam_tr, show_progress=False, exec_mode=exec_mode,
                )
                dt_seq_mfx = time.perf_counter() - t0
                tag_seq_mfx = _read_denoiser_tag(oiiotool, tmp_p / "seq_mfx" / "anim.0001.denoised.exr")

            noisy_seq_maes: list[float] = []
            oidn_seq_maes: list[float] = []
            mfx_seq_maes: list[float] = []
            for frame in range(1, args.frames + 1):
                f_ref = pipeline.read_exr_pixels(tmp_p / "seq_ref" / f"anim.{frame:04d}.exr", oiiotool)
                f_noisy = pipeline.read_exr_pixels(tmp_p / "seq_noisy" / f"anim.{frame:04d}.exr", oiiotool)
                f_oidn = pipeline.read_exr_pixels(tmp_p / "seq_oidn" / f"anim.{frame:04d}.denoised.exr", oiiotool)
                m_noisy = float(np.mean(np.abs(f_noisy - f_ref)))
                m_oidn = float(np.mean(np.abs(f_oidn - f_ref)))
                noisy_seq_maes.append(m_noisy)
                oidn_seq_maes.append(m_oidn)
                if not skip_metalfx:
                    f_mfx = pipeline.read_exr_pixels(tmp_p / "seq_mfx" / f"anim.{frame:04d}.denoised.exr", oiiotool)
                    m_mfx = float(np.mean(np.abs(f_mfx - f_ref)))
                    mfx_seq_maes.append(m_mfx)
                    print(
                        f"SEQ frame {frame:04d} MAE_vs_ref: noisy={m_noisy:.6f} OIDN={m_oidn:.6f} MetalFX={m_mfx:.6f}",
                        flush=True,
                    )
                else:
                    print(
                        f"SEQ frame {frame:04d} MAE_vs_ref: noisy={m_noisy:.6f} OIDN={m_oidn:.6f} MetalFX=skipped",
                        flush=True,
                    )

            print(
                f"SEQ({args.frames}) Ref({args.ref_spp}spp): wall={dt_seq_ref:.2f}s rendered={seq_ref['frames_rendered_now']}",
                flush=True,
            )
            print(
                f"SEQ({args.frames}) Noisy({args.spp}spp): wall={dt_seq_noisy:.2f}s rendered={seq_noisy['frames_rendered_now']} "
                f"mean_MAE_vs_ref={sum(noisy_seq_maes)/len(noisy_seq_maes):.6f}",
                flush=True,
            )
            print(
                f"SEQ({args.frames}) OIDN       : wall={dt_seq_oidn:.2f}s rendered={seq_oidn['frames_rendered_now']} "
                f"mean_MAE_vs_ref={sum(oidn_seq_maes)/len(oidn_seq_maes):.6f}",
                flush=True,
            )
            if not skip_metalfx and seq_mfx is not None:
                print(
                    f"SEQ({args.frames}) MetalFX    : wall={dt_seq_mfx:.2f}s rendered={seq_mfx['frames_rendered_now']} "
                    f"tag={tag_seq_mfx} mean_MAE_vs_ref={sum(mfx_seq_maes)/len(mfx_seq_maes):.6f}",
                    flush=True,
                )

            # Gate MetalFX quality against the converged reference whenever MetalFX actually ran
            # (or when --require-metalfx is set). OIDN is reported alongside without gating on it.
            if not skip_metalfx:
                if args.require_metalfx and (tag_mfx != "MetalFX" or tag_seq_mfx != "MetalFX"):
                    failures.append(
                        f"MetalFX fell back to OIDN (still tag={tag_mfx!r}, seq tag={tag_seq_mfx!r})"
                    )
                if tag_mfx == "MetalFX":
                    if denoise_mfx_s <= 0.0:
                        failures.append(f"MetalFX still denoise time was {denoise_mfx_s:.3f}s (expected > 0)")
                    if still_mfx_vs_ref is None or still_mfx_vs_ref >= still_noisy_vs_ref:
                        failures.append(
                            f"MetalFX still is not closer to reference than noisy "
                            f"(MetalFX={still_mfx_vs_ref:.6f} >= noisy={still_noisy_vs_ref:.6f})"
                        )
                if tag_seq_mfx == "MetalFX":
                    for idx, (m_mfx, m_noisy) in enumerate(zip(mfx_seq_maes, noisy_seq_maes), 1):
                        if m_mfx >= m_noisy:
                            failures.append(
                                f"MetalFX seq frame {idx:04d} is not closer to reference than noisy "
                                f"(MetalFX={m_mfx:.6f} >= noisy={m_noisy:.6f})"
                            )
                if tag_mfx != "MetalFX" and not args.require_metalfx:
                    print("NOTE: Metal GPU unavailable in this environment; driver fell back cleanly to OIDN.", flush=True)

        if failures:
            print("FAIL " + "; ".join(failures), flush=True)
            os._exit(1)
        print(
            f"PASS verify_final_metalfx (device={args.device}, spp={args.spp}, ref_spp={args.ref_spp}, "
            f"frames={args.frames})",
            flush=True,
        )
    finally:
        maya.standalone.uninitialize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
