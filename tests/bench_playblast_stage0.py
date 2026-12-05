"""Playblast Stage 0 measurement spike (mayapy).

Measures the four Stage 0 probes from reference/playblast-PLAN.md against a Maya scene:
  A, export: per-frame export_stage vs single mayaUSDExport(frameRange=...) + one Moldavite post-pass,
     with and without cycles_render.single_threaded, timing Maya eval, export writing and post-pass.
  B, session stepping: 10 frames at 960x540, 8 spp in one --serve session comparing per-frame stages
     (TransferContent) vs one time-sampled stage stepped with --time.
  C, BVH: the same 10 frames in --serve with --bvh static vs --bvh dynamic.
  D, denoise: 20 consecutive frames in a warm session at 960x540 and 1280x720 comparing no denoise,
     Cycles' own OIDN (fast and balanced) and silica_oidn.KeptDenoiser (median ms).

Writes one JSON file (bench_playblast_stage0.json) into the output folder and prints a short table.
Cleans up only temporary files it created inside its output folder.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

MAYA_SCRIPTS = Path(__file__).resolve().parents[1] / "maya_scripts"
if str(MAYA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(MAYA_SCRIPTS))


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 4) if values else 0.0


def _median_ms(values: list[float]) -> float:
    return round(statistics.median(values) * 1000.0, 2) if values else 0.0


class _TimingCmds:
    """Proxy around maya.cmds that records mayaUSDExport wall time while keeping __name__ intact."""

    def __init__(self, cmds):
        self._cmds = cmds
        self.export_write_s = 0.0

    def mayaUSDExport(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return self._cmds.mayaUSDExport(*args, **kwargs)
        finally:
            self.export_write_s += time.perf_counter() - t0

    def __getattr__(self, name: str):
        return getattr(self._cmds, name)


def _select_camera(cmds, requested: str | None) -> str:
    if requested:
        return requested
    try:
        import silica_maya as silica

        return silica.select_sequence_camera()
    except Exception:
        pass
    for cam in cmds.ls(type="camera", long=True) or []:
        if cmds.getAttr(f"{cam}.renderable"):
            parent = cmds.listRelatives(cam, parent=True, fullPath=True) or [cam]
            return parent[0]
    return "persp"


def _base_cfg(spp: int = 8) -> dict:
    """Minimal Render Settings dict for cycles_render.driver_command / command_for."""
    return {
        "max_depth": 8,
        "max_diffuse_depth": 4,
        "max_glossy_depth": 4,
        "max_mirror_depth": 4,
        "adaptive": False,
        "adaptive_error": 0.0,
        "sample_clamping": False,
        "sample_clamping_value": 0.0,
        "transparent_background": False,
        "shading_mode": "full_pathtracing",
        "enable_gi": True,
        "enable_reflections": True,
        "enable_refractions": True,
        "enable_motion_blur": False,
        "shutter": 0.5,
        "shutter_position": "center",
        "pixel_filter_type": "blackman_harris",
        "pixel_filter_width": 1.5,
        "sampling_seed": 0,
        "lock_sampling_pattern": True,
        "render_time_limit_seconds": 0.0,
        "denoise": False,
        "oidn_quality": "high",
        "oidn_device": "auto",
        "oidn_clean_aux": False,
        "oidn_use_aovs": False,
        "spp": spp,
    }


def _prepared_meta(install, usd: Path, camera_path: str, width: int, height: int, spp: int,
                   cfg: dict, device: str, assets: list[str], time_code: float | None = None) -> dict:
    """Build a meta dict compatible with cycles_render.command_for."""
    return {
        "width": width,
        "height": height,
        "spp": spp,
        "region": None,
        "time": time_code,
        "cycles": {
            "root": str(install.root),
            "usd": str(usd),
            "camera": camera_path,
            "device": device,
            "settings": dict(cfg),
            "ipr": True,
            "assets": list(assets),
        },
    }


def _run_silica_post_pass(cmds, usd_path: Path, *, camera: str, width: int, height: int, spp: int,
                          frame: float) -> dict:
    """Run Moldavite's post-export (_author_*) steps once on an already-exported time-sampled stage."""
    from pxr import Usd, UsdGeom

    import cycles_materials
    import cycles_render
    import maya_usd_lights

    t0 = time.perf_counter()
    cam_shape = cycles_render._camera_shape(cmds, camera)
    stage = Usd.Stage.Open(str(usd_path))
    time_code = Usd.TimeCode(frame)
    camera_path = cycles_render._usd_path_of(cmds, cam_shape)
    camera_prim = stage.GetPrimAtPath(camera_path)
    if not camera_prim or not camera_prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"Time-sampled stage missing camera {camera_path}")

    camera_path, _ = cycles_render._fit_camera(
        cmds, stage, cam_shape, camera_path, width, height, enable_dof=True, time=time_code
    )
    cycles_render._hide_unrendered(cmds, stage)
    materials, _ = cycles_materials.scene_materials(cmds, motion_blur=False)
    cycles_render._author_mesh_material_bindings(cmds, stage, materials, time_code)
    displaced = cycles_render.displaced_shapes(cmds, materials)
    per_mesh, _ = cycles_render.apply_arnold_shape_displacement(cmds, materials)
    cycles_render._author_subdivision(cmds, stage, time_code, displaced)
    cycles_render._author_displacement_primvars(cmds, stage, per_mesh)
    cycles_render._author_curve_shapes(cmds, stage)
    cycles_materials.author_networks(stage, materials)

    scene_paths = cycles_render._visible_maya_scene_paths(cmds)
    receivers, prototype_sources, source_cache = set(), {}, {}
    for path in scene_paths[0]:
        prim = cycles_render._stage_shape_prim(cmds, stage, path)
        if prim:
            kind = prim.GetTypeName()
            if kind in cycles_render._USD_GEOMETRY:
                receivers.add(path)
            elif kind == "PointInstancer":
                prototype_sources.update(
                    cycles_render._point_instancer_link_sources(cmds, path, prim, source_cache)
                )
    cycles_render._bind_prototype_materials(cmds, stage, prototype_sources)
    cycles_render._author_object_flags(
        cmds, stage, enable_shadows=True, clay=False, prototype_sources=prototype_sources
    )
    globals_node = "silicaGlobals"
    fallback_sky = (
        cmds.objExists(globals_node)
        and cmds.attributeQuery("fallbackIgnoresMeshLights", node=globals_node, exists=True)
        and bool(cmds.getAttr(f"{globals_node}.fallbackIgnoresMeshLights"))
    )
    emitters, emissive_meshes = {}, set()
    cycles_render._author_mesh_lights(
        cmds, stage, fallback_sky=fallback_sky,
        emitter_paths=emitters, emissive_meshes=emissive_meshes,
    )
    lights = maya_usd_lights.author_lights(stage, cycles_render._rendered_lights(cmds))
    emitters.update(
        (entry["shape"], entry["prim"])
        for entry in lights["authored"]
        if entry["type"] in cycles_render._HDCYCLES_LIGHT_TYPES
    )
    link_index = cycles_render._DagIndex(cmds)
    link_lights = emitters.keys() | emissive_meshes
    closure = cycles_render.link_closure(
        cmds, link_lights, receivers, emissive_meshes=emissive_meshes,
        prototype_sources=prototype_sources, index=link_index,
    )
    casting = cycles_render._shadow_blockers(cmds, receivers.union(*prototype_sources.values()))
    shadows = cycles_render.shadow_link_closure(
        cmds, link_lights, receivers, emissive_meshes=emissive_meshes,
        prototype_sources=prototype_sources, index=link_index,
        casting=casting, illumination=closure,
    )
    cycles_render.author_light_collections(
        cmds, stage, closure, emitters, receivers,
        prototype_sources=prototype_sources, casting=casting, shadow_closure=shadows,
    )
    cycles_render._author_render_settings(stage, camera_path, width, height, spp)
    t_save = time.perf_counter()
    stage.GetRootLayer().Save()
    save_s = time.perf_counter() - t_save
    total_s = time.perf_counter() - t0
    assets = cycles_render._asset_paths(stage, usd_path)
    return {
        "camera": camera_path,
        "assets": assets,
        "post_pass_s": round(total_s, 4),
        "save_s": round(save_s, 4),
    }


def probe_export(cmds, frames: list[int], camera: str, width: int, height: int,
                 work_dir: Path) -> tuple[dict, dict]:
    """Probe A: per-frame export_stage vs single mayaUSDExport(frameRange) + one Moldavite post-pass."""
    import cycles_render

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    cam_shape = cycles_render._camera_shape(cmds, camera)
    cam_transform = (cmds.listRelatives(cam_shape, parent=True) or [cam_shape])[0]
    export_default_cams = cam_transform.split("|")[-1] in cycles_render._STARTUP_CAMERAS
    start, end = frames[0], frames[-1]

    results = {}
    reusable: dict = {}

    for mode, use_single_thread in (("threaded", False), ("single_threaded", True)):
        mode_dir = work_dir / f"probe_a_{mode}"
        mode_dir.mkdir(parents=True, exist_ok=True)
        ctx = cycles_render.single_threaded(cmds) if use_single_thread else contextlib.nullcontext()
        per_frame_records = []
        per_frame_paths = []

        with cycles_render.without_cached_playback(cmds), ctx:
            # 1. Per-frame export_stage for every frame
            for f in frames:
                t_eval = time.perf_counter()
                cmds.currentTime(f, update=True)
                eval_s = time.perf_counter() - t_eval

                usd = mode_dir / f"frame_{f:04d}.cycles.usd"
                timing_cmds = _TimingCmds(cmds)
                t_exp = time.perf_counter()
                report = cycles_render.export_stage(
                    timing_cmds, usd, camera=camera, width=width, height=height, spp=8
                )
                export_total_s = time.perf_counter() - t_exp
                write_s = timing_cmds.export_write_s
                post_s = max(0.0, export_total_s - write_s)
                per_frame_records.append({
                    "frame": f,
                    "maya_eval_s": round(eval_s, 4),
                    "export_write_s": round(write_s, 4),
                    "post_pass_s": round(post_s, 4),
                    "total_s": round(eval_s + export_total_s, 4),
                })
                if mode == "threaded" and len(per_frame_paths) < 10:
                    per_frame_paths.append((f, usd, report["camera"], report["assets"]))
                else:
                    usd.unlink(missing_ok=True)

            # 2. One mayaUSDExport(frameRange=...) for the whole range
            ts_usd = mode_dir / f"range_{start}_{end}.cycles.usd"
            t_eval = time.perf_counter()
            cmds.currentTime(start, update=True)
            ts_eval_s = time.perf_counter() - t_eval

            t_write = time.perf_counter()
            cmds.mayaUSDExport(
                file=str(ts_usd),
                excludeExportTypes=["Lights"],
                shadingMode="useRegistry",
                convertMaterialsTo=["UsdPreviewSurface"],
                exportUVs=True,
                mergeTransformAndShape=True,
                exportDisplayColor=True,
                defaultCameras=export_default_cams,
                legacyMaterialScope=False,
                materialsScopeName=cycles_render.MATERIALS_SCOPE_NAME,
                defaultPrim="None",
                writeDefaults=True,
                exportInstances=False,
                renderLayerMode="currentLayer",
                defaultMeshScheme="none",
                frameRange=(float(start), float(end)),
            )
            ts_write_s = time.perf_counter() - t_write

            # 3. Moldavite post-pass once on that time-sampled stage
            cmds.currentTime(start, update=True)
            post_info = _run_silica_post_pass(
                cmds, ts_usd, camera=camera, width=width, height=height, spp=8, frame=float(start)
            )
            if mode == "threaded":
                reusable["per_frame_10"] = per_frame_paths
                reusable["time_sampled_usd"] = ts_usd
                reusable["camera_path"] = post_info["camera"]
                reusable["assets"] = post_info["assets"]
            else:
                ts_usd.unlink(missing_ok=True)

        n = len(frames)
        pf_total = sum(r["total_s"] for r in per_frame_records)
        ts_total = ts_eval_s + ts_write_s + post_info["post_pass_s"]
        results[mode] = {
            "frame_count": n,
            "per_frame_export": {
                "frames": per_frame_records,
                "total_s": round(pf_total, 4),
                "mean_per_frame_s": round(pf_total / n, 4),
                "median_maya_eval_s": _median([r["maya_eval_s"] for r in per_frame_records]),
                "median_export_write_s": _median([r["export_write_s"] for r in per_frame_records]),
                "median_post_pass_s": _median([r["post_pass_s"] for r in per_frame_records]),
                "median_total_s": _median([r["total_s"] for r in per_frame_records]),
            },
            "time_sampled_export": {
                "maya_eval_setup_s": round(ts_eval_s, 4),
                "export_write_total_s": round(ts_write_s, 4),
                "post_pass_once_s": post_info["post_pass_s"],
                "post_pass_save_s": post_info["save_s"],
                "total_s": round(ts_total, 4),
                "amortized_per_frame_s": round(ts_total / n, 4),
                "est_chunk8_per_frame_s": round(ts_write_s / n + post_info["post_pass_s"] / 8.0, 4),
                "est_chunk16_per_frame_s": round(ts_write_s / n + post_info["post_pass_s"] / 16.0, 4),
            },
        }
    return results, reusable


def _serve_render(session, cmd: list[str], env: dict, assets: list[str], *, pixels: bool = False):
    cancelled = threading.Event()
    t0 = time.perf_counter()
    reply = session.render(cmd, env, cancelled, assets=assets, pixels=pixels)
    wall_s = time.perf_counter() - t0
    if reply is None or reply.status != "ok":
        raise RuntimeError(
            f"--serve render failed: {session.last_error or 'no reply'}\n{session.log_tail()}"
        )
    return reply, wall_s


def probe_session_stepping(install, reusable: dict, device: str, work_dir: Path) -> dict:
    """Probe B: 10 frames at 960x540, 8 spp in --serve (per-frame stages vs time-sampled --time)."""
    import cycles_preview
    import cycles_render

    width, height, spp = 960, 540, 8
    env = install.env()
    cfg = _base_cfg(spp=spp)
    out_dir = work_dir / "probe_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    # (1) One stage per frame, today's path (TransferContent)
    per_frame_rows = []
    session = cycles_preview.CyclesPreviewSession()
    try:
        for idx, (frame, src_usd, camera_path, assets) in enumerate(reusable["per_frame_10"]):
            staged = session.stage_path()
            shutil.copy2(src_usd, staged)
            exr = out_dir / f"pf_{idx:02d}_f{frame:04d}.exr"
            frame_meta = {
                "exr": str(exr), "aov_paths": {}, "light_group_paths": {},
                "width": width, "height": height, "spp": spp, "region": None, "time": None,
            }
            cmd = cycles_render.driver_command(
                install, staged, frame_meta, cfg, camera_path, device=device, ipr=True
            )
            reply, wall_s = _serve_render(session, cmd, env, assets, pixels=False)
            exr.unlink(missing_ok=True)
            per_frame_rows.append({
                "frame": frame,
                "wall_s": round(wall_s, 4),
                "updated": reply.updated,
                "seconds": dict(reply.seconds),
            })
    finally:
        session.close()

    # (2) One time-sampled stage stepped with --time, the new path
    time_step_rows = []
    session = cycles_preview.CyclesPreviewSession()
    try:
        staged = session.stage_path()
        shutil.copy2(reusable["time_sampled_usd"], staged)
        meta = _prepared_meta(
            install, staged, reusable["camera_path"], width, height, spp,
            cfg, device, reusable["assets"],
        )
        frames_10 = [f for f, *_ in reusable["per_frame_10"]]
        for idx, frame in enumerate(frames_10):
            exr = out_dir / f"ts_{idx:02d}_f{frame:04d}.exr"
            cmd = cycles_render.command_for(
                meta, exr=exr, size=(width, height), spp=spp, time=float(frame), ipr=True
            )
            reply, wall_s = _serve_render(session, cmd, env, reusable["assets"], pixels=False)
            exr.unlink(missing_ok=True)
            time_step_rows.append({
                "frame": frame,
                "wall_s": round(wall_s, 4),
                "updated": reply.updated,
                "seconds": dict(reply.seconds),
            })
    finally:
        session.close()

    def _summarize(rows: list[dict]) -> dict:
        warm = rows[1:] if len(rows) > 1 else rows
        return {
            "frames": rows,
            "median_wall_s": _median([r["wall_s"] for r in warm]),
            "median_load_s": _median([float(r["seconds"].get("load", 0.0)) for r in warm]),
            "median_sync_s": _median([float(r["seconds"].get("sync", 0.0)) for r in warm]),
            "median_bvh_s": _median([float(r["seconds"].get("bvh", 0.0)) for r in warm]),
            "median_path_trace_s": _median([float(r["seconds"].get("path_trace", 0.0)) for r in warm]),
            "median_output_s": _median([float(r["seconds"].get("output", 0.0)) for r in warm]),
            "median_render_s": _median([float(r["seconds"].get("render", 0.0)) for r in warm]),
            "warm_paths": sorted({str(r["seconds"].get("stage_update_path", "")) for r in warm}),
        }

    return {
        "resolution": [width, height],
        "spp": spp,
        "per_frame_stage": _summarize(per_frame_rows),
        "time_sampled_stage": _summarize(time_step_rows),
    }


def probe_bvh(install, reusable: dict, device: str, work_dir: Path) -> dict:
    """Probe C: same 10 frames in --serve with --bvh static vs --bvh dynamic."""
    import cycles_preview
    import cycles_render

    width, height, spp = 960, 540, 8
    env = install.env()
    cfg = _base_cfg(spp=spp)
    out_dir = work_dir / "probe_c"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_10 = [f for f, *_ in reusable["per_frame_10"]]
    out = {"resolution": [width, height], "spp": spp}

    for bvh_mode in ("static", "dynamic"):
        rows = []
        session = cycles_preview.CyclesPreviewSession()
        try:
            staged = session.stage_path()
            shutil.copy2(reusable["time_sampled_usd"], staged)
            meta = _prepared_meta(
                install, staged, reusable["camera_path"], width, height, spp,
                cfg, device, reusable["assets"],
            )
            for idx, frame in enumerate(frames_10):
                exr = out_dir / f"bvh_{bvh_mode}_{idx:02d}_f{frame:04d}.exr"
                cmd = cycles_render.command_for(
                    meta, exr=exr, size=(width, height), spp=spp,
                    time=float(frame), bvh=bvh_mode, ipr=True,
                )
                reply, wall_s = _serve_render(session, cmd, env, reusable["assets"], pixels=False)
                exr.unlink(missing_ok=True)
                rows.append({
                    "frame": frame,
                    "wall_s": round(wall_s, 4),
                    "bvh_s": round(float(reply.seconds.get("bvh", 0.0)), 4),
                    "render_s": round(float(reply.seconds.get("render", 0.0)), 4),
                    "stage_update_path": reply.seconds.get("stage_update_path", ""),
                })
        finally:
            session.close()
        warm = rows[1:] if len(rows) > 1 else rows
        out[bvh_mode] = {
            "frames": rows,
            "median_bvh_s": _median([r["bvh_s"] for r in warm]),
            "median_render_s": _median([r["render_s"] for r in warm]),
            "median_wall_s": _median([r["wall_s"] for r in warm]),
        }
    return out


def probe_denoise(install, reusable: dict, frames: list[int], device: str, work_dir: Path) -> dict:
    """Probe D: 20 consecutive frames at 960x540 and 1280x720 in a warm session comparing
    no denoise, Cycles' own OIDN (fast & balanced) and silica_oidn.KeptDenoiser."""
    import cycles_preview
    import cycles_render
    import silica_oidn

    spp = 8
    env = install.env()
    oidn_lib = silica_oidn.library_for(install)
    out_dir = work_dir / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_20 = [frames[i % len(frames)] for i in range(20)]
    warmup_frame = frames[0]
    results = {"spp": spp, "oidn_library": str(oidn_lib) if oidn_lib else None, "resolutions": {}}

    for width, height in ((960, 540), (1280, 720)):
        res_key = f"{width}x{height}"
        res_out = {}

        # Modes using Cycles' own --serve session: none, oidn_fast, oidn_balanced, kept_denoiser
        for mode in ("none", "cycles_oidn_fast", "cycles_oidn_balanced", "kept_denoiser"):
            cfg = _base_cfg(spp=spp)
            use_cycles_oidn = mode in ("cycles_oidn_fast", "cycles_oidn_balanced")
            use_pixels = mode in ("none", "kept_denoiser")
            if use_cycles_oidn:
                cfg["denoise"] = True
                cfg["oidn_quality"] = "fast" if mode == "cycles_oidn_fast" else "balanced"
                cfg["oidn_device"] = "auto"
                cfg["oidn_clean_aux"] = False
                cfg["oidn_use_aovs"] = False

            session = cycles_preview.CyclesPreviewSession()
            try:
                staged = session.stage_path()
                shutil.copy2(reusable["time_sampled_usd"], staged)
                meta = _prepared_meta(
                    install, staged, reusable["camera_path"], width, height, spp,
                    cfg, device, reusable["assets"],
                )
                # Cycles' driver_command skips OIDN when ipr=True; set ipr=False for Cycles OIDN modes.
                meta["cycles"]["ipr"] = not use_cycles_oidn

                def _run_one(frame: int, tag: str):
                    exr = out_dir / f"{res_key}_{mode}_{tag}.exr"
                    denoised_exr = exr.with_name(f"{exr.stem}_denoised{exr.suffix}")
                    cmd = cycles_render.command_for(
                        meta, exr=exr, size=(width, height), spp=spp,
                        time=float(frame), ipr=not use_cycles_oidn,
                    )
                    reply, wall_s = _serve_render(
                        session, cmd, env, reusable["assets"], pixels=use_pixels
                    )
                    exr.unlink(missing_ok=True)
                    denoised_exr.unlink(missing_ok=True)
                    return reply, wall_s

                # Warm-up frame (device, kernels, and OIDN filter)
                warm_reply, _ = _run_one(warmup_frame, "warm")
                if mode == "kept_denoiser" and oidn_lib is not None and warm_reply.pixels is not None:
                    session.denoiser.denoise(warm_reply.pixels, quality="balanced", library=oidn_lib)

                wall_times, render_times, driver_denoise_times, kept_times = [], [], [], []
                for idx, frame in enumerate(seq_20):
                    reply, wall_s = _run_one(frame, f"f{idx:02d}")
                    kept_s = 0.0
                    if mode == "kept_denoiser":
                        if oidn_lib is None or reply.pixels is None:
                            raise RuntimeError("KeptDenoiser unavailable: missing OIDN library or PFM pixels")
                        t_k = time.perf_counter()
                        denoised_pixels = session.denoiser.denoise(
                            reply.pixels, quality="balanced", library=oidn_lib
                        )
                        kept_s = time.perf_counter() - t_k
                        if denoised_pixels is None:
                            raise RuntimeError("KeptDenoiser.denoise returned None")
                    wall_times.append(wall_s + kept_s)
                    render_times.append(float(reply.seconds.get("render", 0.0)))
                    driver_denoise_times.append(float(reply.seconds.get("denoise", 0.0)))
                    kept_times.append(kept_s)

                entry = {
                    "frames": len(seq_20),
                    "median_total_ms": _median_ms(wall_times),
                    "median_render_ms": _median_ms(render_times),
                    "median_driver_denoise_ms": _median_ms(driver_denoise_times),
                }
                if mode == "kept_denoiser":
                    entry["median_kept_denoise_ms"] = _median_ms(kept_times)
                    entry["kept_device"] = session.denoiser.device
                res_out[mode] = entry
            finally:
                session.close()

        base_ms = res_out["none"]["median_total_ms"]
        for mode in ("cycles_oidn_fast", "cycles_oidn_balanced", "kept_denoiser"):
            res_out[mode]["median_delta_vs_none_ms"] = round(
                res_out[mode]["median_total_ms"] - base_ms, 2
            )
        results["resolutions"][res_key] = res_out
    return results


def _print_summary(report: dict) -> None:
    print("\n=== Playblast Stage 0 Benchmark Summary ===")
    print(f"Scene: {report['scene']}  Frames: {report['frame_range'][0]}-{report['frame_range'][1]}  "
          f"Device: {report['device']}")

    if "A_export" in report["probes"]:
        print("\n[Probe A] Export (seconds)")
        print(f"{'Mode':<18} {'PF total':>9} {'PF/f med':>9} {'Eval':>7} {'Write':>7} {'Post':>7} "
              f"{'TS write':>9} {'TS post':>8} {'TS/f':>7} {'Ch8/f':>7} {'Ch16/f':>7}")
        for mode, data in report["probes"]["A_export"].items():
            pf = data["per_frame_export"]
            ts = data["time_sampled_export"]
            print(f"{mode:<18} {pf['total_s']:>9.3f} {pf['median_total_s']:>9.3f} "
                  f"{pf['median_maya_eval_s']:>7.3f} {pf['median_export_write_s']:>7.3f} "
                  f"{pf['median_post_pass_s']:>7.3f} {ts['export_write_total_s']:>9.3f} "
                  f"{ts['post_pass_once_s']:>8.3f} {ts['amortized_per_frame_s']:>7.3f} "
                  f"{ts['est_chunk8_per_frame_s']:>7.3f} {ts['est_chunk16_per_frame_s']:>7.3f}")

    if "B_session_stepping" in report["probes"]:
        b = report["probes"]["B_session_stepping"]
        print(f"\n[Probe B] Session Stepping (warm median s, {b['resolution'][0]}x{b['resolution'][1]}, {b['spp']} spp)")
        print(f"{'Path':<20} {'Wall':>7} {'Load':>7} {'Sync':>7} {'BVH':>7} {'Trace':>7} {'Out':>7} {'UpdatePath'}")
        for name in ("per_frame_stage", "time_sampled_stage"):
            d = b[name]
            print(f"{name:<20} {d['median_wall_s']:>7.4f} {d['median_load_s']:>7.4f} "
                  f"{d['median_sync_s']:>7.4f} {d['median_bvh_s']:>7.4f} "
                  f"{d['median_path_trace_s']:>7.4f} {d['median_output_s']:>7.4f} "
                  f"{','.join(d['warm_paths'])}")

    if "C_bvh" in report["probes"]:
        c = report["probes"]["C_bvh"]
        print(f"\n[Probe C] BVH (warm median s, {c['resolution'][0]}x{c['resolution'][1]}, {c['spp']} spp)")
        print(f"{'BVH Mode':<12} {'BVH':>8} {'Render':>8} {'Wall':>8}")
        for mode in ("static", "dynamic"):
            d = c[mode]
            print(f"{mode:<12} {d['median_bvh_s']:>8.4f} {d['median_render_s']:>8.4f} {d['median_wall_s']:>8.4f}")

    if "D_denoise" in report["probes"]:
        d = report["probes"]["D_denoise"]
        print(f"\n[Probe D] Denoise (warm median ms over 20 frames, {d['spp']} spp)")
        print(f"{'Res':<10} {'Mode':<22} {'Total ms':>9} {'Render ms':>10} {'Denoise ms':>11} {'Delta ms':>9}")
        for res_key, modes in d["resolutions"].items():
            for mode, m in modes.items():
                denoise_ms = m.get("median_kept_denoise_ms", m["median_driver_denoise_ms"])
                delta_ms = m.get("median_delta_vs_none_ms", 0.0)
                print(f"{res_key:<10} {mode:<22} {m['median_total_ms']:>9.2f} "
                      f"{m['median_render_ms']:>10.2f} {denoise_ms:>11.2f} {delta_ms:>9.2f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Path to the Maya scene (.ma/.mb)")
    parser.add_argument("output_dir", type=Path, help="Output folder for JSON results and temp work")
    parser.add_argument("--start", type=int, default=None, help="Start frame (default: playback min)")
    parser.add_argument("--end", type=int, default=None, help="End frame (default: playback max)")
    parser.add_argument("--width", type=int, default=1280, help="Export width for Probe A (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Export height for Probe A (default: 720)")
    parser.add_argument("--camera", default=None, help="Camera name (default: renderable camera or persp)")
    parser.add_argument("--device", default="METAL", help="Cycles device: METAL or CPU (default: METAL)")
    parser.add_argument("--probes", default="A,B,C,D", help="Comma-separated probes to run (default: A,B,C,D)")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary work files inside output_dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    wanted = {p.strip().upper() for p in args.probes.split(",") if p.strip()}
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / f"_stage0_tmp_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)

    import maya.standalone

    maya.standalone.initialize()
    try:
        from maya import cmds
        import cycles_render

        install = cycles_render.require_install()
        cmds.file(str(args.scene.expanduser().resolve()), open=True, force=True, executeScriptNodes=False)
        start = int(cmds.playbackOptions(q=True, minTime=True)) if args.start is None else args.start
        end = int(cmds.playbackOptions(q=True, maxTime=True)) if args.end is None else args.end
        if end < start:
            raise ValueError(f"end frame ({end}) < start frame ({start})")
        frames = list(range(start, end + 1))
        camera = _select_camera(cmds, args.camera)

        report = {
            "scene": str(args.scene.expanduser().resolve()),
            "camera": camera,
            "frame_range": [start, end],
            "resolution": [args.width, args.height],
            "device": args.device,
            "driver": str(install.driver),
            "probes": {},
        }

        # Probe A also produces the reusable per-frame and time-sampled stages for B, C, D.
        if wanted & {"A", "B", "C", "D"}:
            probe_a, reusable = probe_export(cmds, frames, camera, args.width, args.height, work_dir)
            if "A" in wanted:
                report["probes"]["A_export"] = probe_a
        else:
            reusable = {}

        if "B" in wanted:
            report["probes"]["B_session_stepping"] = probe_session_stepping(
                install, reusable, args.device, work_dir
            )
        if "C" in wanted:
            report["probes"]["C_bvh"] = probe_bvh(install, reusable, args.device, work_dir)
        if "D" in wanted:
            report["probes"]["D_denoise"] = probe_denoise(
                install, reusable, frames, args.device, work_dir
            )

        out_json = output_dir / "bench_playblast_stage0.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _print_summary(report)
        print(f"\nWrote {out_json}")
        return 0
    finally:
        maya.standalone.uninitialize()
        if not args.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
