"""Pure-Python unit tests for tests/bench_metalfx.py (no Maya, no GPU, no driver)."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import bench_metalfx


def _write_mfxm(
    path: Path,
    width: int,
    height: int,
    motion_xy: list[tuple[float, float]],
    depth: list[float],
    *,
    flags: int = 0,
    frame_index: int = 0,
) -> None:
    header = bench_metalfx.MFXM_HEADER_STRUCT.pack(
        bench_metalfx.MFXM_MAGIC,
        bench_metalfx.MFXM_VERSION,
        width,
        height,
        flags,
        frame_index,
    )
    motion_flat: list[float] = []
    for mx, my in motion_xy:
        motion_flat.extend((mx, my))
    motion_bytes = struct.pack(f"<{len(motion_flat)}e", *motion_flat)
    depth_bytes = struct.pack(f"<{len(depth)}f", *depth)
    path.write_bytes(header + motion_bytes + depth_bytes)


class BenchMetalFXTest(unittest.TestCase):
    def test_orbit_angles_smooth_then_whip(self) -> None:
        angles = bench_metalfx.orbit_angles_deg(30)
        self.assertEqual(len(angles), 30)
        self.assertEqual(angles[0], 0.0)
        # Smooth 4 deg/frame for frames 0..27.
        for i in range(1, 28):
            self.assertAlmostEqual(angles[i] - angles[i - 1], 4.0)
        # Fast 25 deg/frame whip on the last two steps (frames 27->28, 28->29).
        self.assertAlmostEqual(angles[28] - angles[27], 25.0)
        self.assertAlmostEqual(angles[29] - angles[28], 25.0)

    def test_history_frame_indices(self) -> None:
        self.assertEqual(bench_metalfx.history_frame_indices(30), [5, 10, 20])
        self.assertEqual(bench_metalfx.history_frame_indices(15), [5, 10])
        self.assertEqual(bench_metalfx.history_frame_indices(5), [])

    def test_bench_cases_include_viewport_nomotion(self) -> None:
        names = {c.name for c in bench_metalfx.BENCH_CASES}
        self.assertIn("oidn_1.0x_1spp", names)
        self.assertIn("metalfx_2.0x_1spp", names)
        nomotion = [c for c in bench_metalfx.BENCH_CASES if not c.motion_pass]
        self.assertGreaterEqual(len(nomotion), 1)
        for c in nomotion:
            self.assertEqual(c.denoiser, "metalfx")
            self.assertGreater(c.upscale, 1.0)

    def test_driver_argv_motion_pass_and_fresh_flags(self) -> None:
        stage = {"usd": "/tmp/orbit_000.cycles.usd", "camera_prim": "/Cam", "time": 1.0}
        argv_with = bench_metalfx._driver_argv(
            stage,
            Path("/tmp/out.exr"),
            width=960,
            height=540,
            spp=1,
            denoiser="metalfx",
            upscale=2.0,
            fresh=True,
            motion_pass=True,
        )
        self.assertIn("--motion-pass", argv_with)
        self.assertIn("--fresh", argv_with)
        self.assertIn("metalfx", argv_with)
        self.assertIn("2.000", argv_with)

        argv_without = bench_metalfx._driver_argv(
            stage,
            Path("/tmp/out.exr"),
            width=960,
            height=540,
            spp=1,
            denoiser="metalfx",
            upscale=2.0,
            fresh=False,
            motion_pass=False,
        )
        self.assertNotIn("--motion-pass", argv_without)
        self.assertNotIn("--fresh", argv_without)

    def test_format_table_includes_history_columns(self) -> None:
        report = {
            "width": 960,
            "height": 540,
            "frames": 30,
            "ref_spp": 128,
            "history_frames": [5, 10, 20],
            "cases": {
                "metalfx_2.0x_1spp_nomotion": {
                    "cold_frame0_ms": 420.0,
                    "warm_mean_ms": 78.5,
                    "warm_median_ms": 77.0,
                    "warm_p95_ms": 84.0,
                    "warm_path_trace_mean_ms": 41.0,
                    "mae_history": {"f005": 0.0029, "f010": 0.0021, "f020": 0.0017},
                    "mae_steady_mid_frame": 0.0019,
                    "mae_last_frame_ghosting": 0.0024,
                }
            },
        }
        table = bench_metalfx._format_table(report)
        self.assertIn("MAE(f5)", table)
        self.assertIn("MAE(f10)", table)
        self.assertIn("MAE(f20)", table)
        self.assertIn("metalfx_2.0x_1spp_nomotion", table)
        self.assertIn("0.00290", table)
        self.assertIn("0.00170", table)

    def test_bench_cases_exclude_once_mode(self) -> None:
        names = {c.name for c in bench_metalfx.BENCH_CASES}
        self.assertNotIn("metalfx_1.5x_2spp_once", names)
        self.assertNotIn("metalfx_1.5x_4spp_once", names)

    def test_driver_argv_omits_time_when_none(self) -> None:
        stage = {"usd": "/tmp/static_000.cycles.usda", "camera_prim": "/World/StaticCam", "time": None}
        argv = bench_metalfx._driver_argv(
            stage,
            Path("/tmp/out.exr"),
            width=960,
            height=540,
            spp=1,
            denoiser="metalfx",
            upscale=1.5,
            fresh=False,
            motion_pass=False,
        )
        self.assertNotIn("--time", argv)
        self.assertNotIn("--motion-pass", argv)
        self.assertNotIn("--denoiser-iterations", argv)

    def test_static_stage_stripping_and_builtin_usda(self) -> None:
        class _FakeAttr:
            def __init__(self, samples: dict[float, object], default: object = None):
                self._samples = dict(samples)
                self._default = default

            def GetTimeSamples(self):
                return sorted(self._samples)

            def Get(self, t=None):
                if t is None:
                    return self._default
                return self._samples.get(t, self._default)

            def Clear(self):
                self._samples.clear()
                self._default = None

            def Set(self, value):
                self._default = value

        class _FakePrim:
            def __init__(self, attrs):
                self._attrs = attrs

            def GetAttributes(self):
                return self._attrs

        class _FakeLayer:
            def __init__(self):
                self.cleared_start = False
                self.cleared_end = False

            def ClearStartTimeCode(self):
                self.cleared_start = True

            def ClearEndTimeCode(self):
                self.cleared_end = True

        class _FakeStage:
            def __init__(self, prims):
                self._prims = prims
                self._layer = _FakeLayer()

            def TraverseAll(self):
                return self._prims

            def GetRootLayer(self):
                return self._layer

        a_anim = _FakeAttr({1.0: (1.0, 2.0, 3.0), 2.0: (4.0, 5.0, 6.0)})
        a_static = _FakeAttr({}, default=42.0)
        stage = _FakeStage([_FakePrim([a_anim, a_static])])
        self.assertEqual(bench_metalfx.count_stage_time_samples(stage), 1)
        stripped = bench_metalfx.strip_stage_time_samples(stage, 1.0)
        self.assertEqual(stripped, 1)
        self.assertEqual(bench_metalfx.count_stage_time_samples(stage), 0)
        self.assertEqual(a_anim.Get(), (1.0, 2.0, 3.0))
        self.assertEqual(a_static.Get(), 42.0)
        self.assertTrue(stage.GetRootLayer().cleared_start)
        self.assertTrue(stage.GetRootLayer().cleared_end)

        with tempfile.TemporaryDirectory() as tmp:
            usda_path = Path(tmp) / "static.usda"
            entry = bench_metalfx.write_static_test_stage(usda_path, width=960, height=540)
            self.assertIsNone(entry["time"])
            self.assertEqual(entry["camera_prim"], "/World/StaticCam")
            text = usda_path.read_text(encoding="utf-8")
            self.assertIn('def Camera "StaticCam"', text)
            self.assertNotIn("timeSamples", text)

    def test_select_cases_and_static_camera_table(self) -> None:
        picked = bench_metalfx.select_cases(["metalfx_1.5x_2spp", "oidn_1.0x_1spp"])
        self.assertEqual([c.name for c in picked], ["metalfx_1.5x_2spp", "oidn_1.0x_1spp"])
        with self.assertRaises(ValueError):
            bench_metalfx.select_cases(["nonexistent_case"])

        report = {
            "width": 960,
            "height": 540,
            "frames": 16,
            "ref_spp": 128,
            "static_camera": True,
            "history_frames": [5, 10],
            "cases": {
                "metalfx_1.5x_1spp": {
                    "cold_frame0_ms": 300.0,
                    "warm_mean_ms": 80.0,
                    "warm_median_ms": 79.0,
                    "warm_p95_ms": 85.0,
                    "warm_path_trace_mean_ms": 45.0,
                    "mae_history": {"f005": 0.0025, "f010": 0.0018},
                    "mae_steady_mid_frame": 0.0020,
                    "mae_last_frame_ghosting": 0.0015,
                    "mae_per_frame": {f"f{i:03d}": round(0.005 - i * 0.0002, 5) for i in range(16)},
                }
            },
        }
        table = bench_metalfx._format_table(report)
        self.assertIn("[static-camera]", table)
        self.assertIn("Per-frame MAE (static camera):", table)
        self.assertIn("f000", table)
        self.assertIn("f015", table)

    def test_analyze_cycles_viewport_metalfx_summary(self) -> None:
        import json
        from tests import analyze_cycles_viewport

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "results.json").write_text(json.dumps({
                "ran": ["metalfx"],
                "spp": 16,
                "errors": [],
                "metalfx": {
                    "1x": {
                        "upscale": 1.0,
                        "camera_move": {"first_image_s": 0.12, "converged_s": 0.45, "status": "ok"},
                        "frame_step": {"first_image_s": 0.10, "converged_s": 0.42, "status": "ok"},
                    },
                    "2x": {
                        "upscale": 2.0,
                        "camera_move": {"first_image_s": 0.08, "converged_s": 0.30, "status": "ok"},
                        "frame_step": {"first_image_s": 0.07, "converged_s": 0.28, "status": "ok"},
                    },
                    "oidn_roundtrip": {"mean_ratio": 1.001, "structure_corr": 0.999},
                },
                "metalfx_checks": {
                    "oidn_before_converged": True,
                    "depth_aov_overlay_no_errors": True,
                    "oidn_roundtrip_matches": True,
                },
            }))
            summary = analyze_cycles_viewport.summarise(folder)
            self.assertEqual(summary["metalfx"]["2x"]["upscale"], 2.0)
            self.assertTrue(summary["metalfx_checks"]["oidn_roundtrip_matches"])
            self.assertEqual(analyze_cycles_viewport.main([str(folder)]), 0)

    def test_still_character_orbit_matrix_and_builtin_usda(self) -> None:
        # Base camera at (0, 1, 5) looking down -Z, orbiting around (0, 1, 0) by +90 deg -> (+5, 1, 0).
        base = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 1.0, 5.0, 1.0),
        )
        m0 = bench_metalfx.orbit_matrix_4x4(base, (0.0, 1.0, 0.0), 0.0)
        for r in range(4):
            for c in range(4):
                self.assertAlmostEqual(m0[r][c], base[r][c], places=6)

        m90 = bench_metalfx.orbit_matrix_4x4(base, (0.0, 1.0, 0.0), 90.0)
        self.assertAlmostEqual(m90[3][0], 5.0, places=6)
        self.assertAlmostEqual(m90[3][1], 1.0, places=6)
        self.assertAlmostEqual(m90[3][2], 0.0, places=6)
        # Camera forward (0, 0, -1) rotates to (-1, 0, 0) pointing back at the pivot.
        self.assertAlmostEqual(-m90[2][0], -1.0, places=6)
        self.assertAlmostEqual(-m90[2][2], 0.0, places=6)

        # Keyed orbit samples cover -1 .. N so --motion-pass has valid T-1 and T+1 endpoints.
        angles = bench_metalfx.orbit_angles_deg(6)
        keyed = bench_metalfx._still_orbit_keyed_angles(angles)
        self.assertEqual(len(keyed), 8)
        self.assertEqual(keyed[0], (-1.0, -4.0))
        self.assertEqual(keyed[1], (0.0, 0.0))
        self.assertEqual(keyed[-1][0], 6.0)

        with tempfile.TemporaryDirectory() as tmp:
            orbit_usd = Path(tmp) / "stages" / "still_orbit.cycles.usda"
            stages = bench_metalfx.write_still_orbit_test_stage(
                orbit_usd, num_frames=10, width=960, height=540
            )
            self.assertEqual(len(stages), 10)
            self.assertEqual(stages[0]["camera_prim"], "/Bench_MetalFX_StillCam")
            self.assertEqual(stages[0]["time"], 0.0)
            self.assertEqual(stages[9]["time"], 9.0)
            base_text = (orbit_usd.parent / "still_base.cycles.usda").read_text(encoding="utf-8")
            orbit_text = orbit_usd.read_text(encoding="utf-8")
            self.assertNotIn("timeSamples", base_text)
            self.assertIn("subLayers = [@./still_base.cycles.usda@]", orbit_text)
            self.assertIn('def Camera "Bench_MetalFX_StillCam"', orbit_text)
            self.assertIn("xformOp:transform.timeSamples", orbit_text)
            self.assertIn("-1:", orbit_text)
            self.assertIn("10:", orbit_text)

        report = {
            "width": 960,
            "height": 540,
            "frames": 30,
            "ref_spp": 128,
            "still_character": True,
            "history_frames": [5, 10, 20],
            "cases": {
                "metalfx_1.5x_1spp": {
                    "cold_frame0_ms": 420.0,
                    "warm_mean_ms": 84.0,
                    "warm_median_ms": 83.0,
                    "warm_p95_ms": 89.0,
                    "warm_path_trace_mean_ms": 46.0,
                    "mae_history": {"f005": 0.0031, "f010": 0.0029, "f020": 0.0025},
                    "mae_steady_mid_frame": 0.0028,
                    "mae_last_frame_ghosting": 0.0020,
                },
                "metalfx_1.5x_1spp_nomotion": {
                    "cold_frame0_ms": 425.0,
                    "warm_mean_ms": 82.0,
                    "warm_median_ms": 81.5,
                    "warm_p95_ms": 87.0,
                    "warm_path_trace_mean_ms": 44.0,
                    "mae_history": {"f005": 0.0031, "f010": 0.0029, "f020": 0.0025},
                    "mae_steady_mid_frame": 0.0028,
                    "mae_last_frame_ghosting": 0.0020,
                },
            },
        }
        table = bench_metalfx._format_table(report)
        self.assertIn("[still-character]", table)
        self.assertIn("metalfx_1.5x_1spp_nomotion", table)

    def test_static_camera_and_still_character_mutually_exclusive(self) -> None:
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            with self.assertRaises(SystemExit) as ctx:
                bench_metalfx.main(["--static-camera", "--still-character"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("cannot be used together", buf.getvalue())

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            with self.assertRaises(SystemExit) as ctx:
                bench_metalfx.main(["--deforming-test", "--still-character"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("cannot be used together", buf.getvalue())

    def test_viewport_cases_and_deforming_orbit_test_stages(self) -> None:
        by_name = {c.name: c for c in bench_metalfx.BENCH_CASES}
        for name, upscale in (("metalfx_1.5x_1spp_viewport", 1.5), ("metalfx_2.0x_1spp_viewport", 2.0)):
            self.assertIn(name, by_name)
            case = by_name[name]
            self.assertEqual(case.denoiser, "metalfx")
            self.assertEqual(case.upscale, upscale)
            self.assertEqual(case.spp, 1)
            self.assertFalse(case.motion_pass)
            self.assertTrue(case.strip_time_samples)
            self.assertFalse(case.deform_aov)

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            stages = bench_metalfx.write_deforming_orbit_test_stages(
                work_dir, num_frames=5, width=960, height=540
            )
            self.assertEqual(len(stages), 5)
            texts: list[str] = []
            for idx, entry in enumerate(stages):
                self.assertEqual(entry["index"], idx)
                self.assertIsNone(entry["time"])
                self.assertTrue(entry["viewport_stripped"])
                self.assertEqual(entry["camera_prim"], "/World/DeformCam")
                text = Path(entry["usd"]).read_text(encoding="utf-8")
                self.assertNotIn("timeSamples", text)
                self.assertIn('def Mesh "DeformingFlag"', text)
                self.assertIn('def Cube "RigidMover"', text)
                texts.append(text)
            # Frame 0 and frame 1 differ in points/transforms while keeping identical topology.
            self.assertNotEqual(texts[0], texts[1])

            # build_viewport_orbit_from_stages strips each frame and sets time = None.
            src_stages = [
                {"index": 0, "frame": 1, "angle_deg": 0.0, "usd": str(work_dir / "orbit_000.cycles.usd"),
                 "camera_prim": "/Cam", "time": 1.0},
                {"index": 1, "frame": 2, "angle_deg": 4.0, "usd": str(work_dir / "orbit_001.cycles.usd"),
                 "camera_prim": "/Cam", "time": 2.0},
            ]
            seen_calls: list[tuple[Path, Path, object]] = []

            def _fake_strip(src: Path, dst: Path, sample_time=None) -> int:
                seen_calls.append((src, dst, sample_time))
                dst.write_text("#usda 1.0\n", encoding="utf-8")
                return 3

            with mock.patch.object(bench_metalfx, "strip_usd_file_time_samples", side_effect=_fake_strip):
                baked = bench_metalfx.build_viewport_orbit_from_stages(src_stages, work_dir)
            self.assertEqual(len(baked), 2)
            self.assertEqual(len(seen_calls), 2)
            self.assertEqual(seen_calls[0][2], 1.0)
            self.assertEqual(seen_calls[1][2], 2.0)
            for idx, entry in enumerate(baked):
                self.assertIsNone(entry["time"])
                self.assertTrue(entry["viewport_stripped"])
                self.assertTrue(Path(entry["usd"]).name.startswith(f"viewport_{idx:03d}"))

        table = bench_metalfx._format_table({
            "width": 960,
            "height": 540,
            "frames": 30,
            "ref_spp": 128,
            "deforming_test": True,
            "history_frames": [5, 10, 20],
            "cases": {
                "metalfx_2.0x_1spp_viewport": {
                    "cold_frame0_ms": 200.0,
                    "warm_mean_ms": 70.0,
                    "warm_median_ms": 69.0,
                    "warm_p95_ms": 74.0,
                    "warm_path_trace_mean_ms": 38.0,
                    "mae_history": {"f005": 0.0034, "f010": 0.0030, "f020": 0.0027},
                    "mae_steady_mid_frame": 0.0028,
                    "mae_last_frame_ghosting": 0.0031,
                }
            },
        })
        self.assertIn("[deforming-test]", table)
        self.assertIn("metalfx_2.0x_1spp_viewport", table)

    def test_deformaov_cases_and_selection(self) -> None:
        by_name = {c.name: c for c in bench_metalfx.BENCH_CASES}
        for name, upscale in (
            ("metalfx_1.5x_1spp_deformaov", 1.5),
            ("metalfx_2.0x_1spp_deformaov", 2.0),
        ):
            self.assertIn(name, by_name)
            case = by_name[name]
            self.assertEqual(case.denoiser, "metalfx")
            self.assertEqual(case.upscale, upscale)
            self.assertEqual(case.spp, 1)
            self.assertFalse(case.motion_pass)
            self.assertTrue(case.strip_time_samples)
            self.assertTrue(case.deform_aov)

        picked = bench_metalfx.select_cases(["metalfx_1.5x_1spp", "metalfx_1.5x_1spp_deformaov"])
        self.assertEqual([c.name for c in picked], ["metalfx_1.5x_1spp", "metalfx_1.5x_1spp_deformaov"])
        self.assertFalse(picked[0].deform_aov)
        self.assertTrue(picked[1].deform_aov)

    def test_compute_mesh_deform_deltas(self) -> None:
        p0 = [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)]
        p1 = [(0.25, -0.5, 1.0), (1.5, 2.0, 2.0)]

        # Frame 0 (no previous points) -> zeros.
        self.assertEqual(
            bench_metalfx.compute_mesh_deform_deltas(None, p0),
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        )

        # Stationary transform: exact object-space P_prev - P_curr.
        deltas = bench_metalfx.compute_mesh_deform_deltas(p0, p1)
        self.assertAlmostEqual(deltas[0][0], -0.25, places=6)
        self.assertAlmostEqual(deltas[0][1], 0.5, places=6)
        self.assertAlmostEqual(deltas[0][2], -1.0, places=6)
        self.assertAlmostEqual(deltas[1][0], -0.5, places=6)
        self.assertAlmostEqual(deltas[1][1], 0.0, places=6)
        self.assertAlmostEqual(deltas[1][2], 1.0, places=6)

        # Topology change (different vertex count) -> zeros.
        self.assertEqual(
            bench_metalfx.compute_mesh_deform_deltas(p0, p1 + [(0.0, 0.0, 0.0)]),
            [(0.0, 0.0, 0.0)] * 3,
        )

        # Moving transform (scale 2x + translation) + deformation: verify VectorTransform(Obj->World)
        # equals P_prev_world - P_curr_world.
        m_prev = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0, 1.0),
        )
        m_curr = (
            (2.0, 0.0, 0.0, 0.0),
            (0.0, 2.0, 0.0, 0.0),
            (0.0, 0.0, 2.0, 0.0),
            (3.0, 1.0, 0.0, 1.0),
        )
        deltas_xf = bench_metalfx.compute_mesh_deform_deltas(p0, p1, m_prev, m_curr)
        for prev_pt, curr_pt, d_obj in zip(p0, p1, deltas_xf):
            pw_prev = bench_metalfx._mat4_transform_point(m_prev, prev_pt)
            pw_curr = bench_metalfx._mat4_transform_point(m_curr, curr_pt)
            # Linear part of m_curr applied to d_obj (matching Cycles VectorTransform VECTOR):
            d_world = (
                d_obj[0] * m_curr[0][0] + d_obj[1] * m_curr[1][0] + d_obj[2] * m_curr[2][0],
                d_obj[0] * m_curr[0][1] + d_obj[1] * m_curr[1][1] + d_obj[2] * m_curr[2][1],
                d_obj[0] * m_curr[0][2] + d_obj[1] * m_curr[1][2] + d_obj[2] * m_curr[2][2],
            )
            for axis in range(3):
                self.assertAlmostEqual(d_world[axis], pw_prev[axis] - pw_curr[axis], places=6)

    def test_author_deform_delta_primvar_on_fake_stage(self) -> None:
        class _FakePrimvar:
            def __init__(self, name: str, type_name: str, interp: str):
                self.name = name
                self.type_name = type_name
                self.interp = interp
                self.value = None

            def Set(self, val):
                self.value = val

        class _FakeAttr:
            def __init__(self, value):
                self._value = value

            def Get(self):
                return self._value

        class _FakePrim:
            def __init__(self, path: str, type_name: str, points=None):
                self._path = path
                self._type = type_name
                self._points = points
                self.primvars: dict[str, _FakePrimvar] = {}

            def GetPath(self):
                return self._path

            def GetTypeName(self):
                return self._type

            def GetAttribute(self, name: str):
                if name == "points" and self._points is not None:
                    return _FakeAttr(self._points)
                return None

            def CreatePrimvar(self, name: str, type_name: str, interp: str):
                pv = _FakePrimvar(name, type_name, interp)
                self.primvars[name] = pv
                return pv

        class _FakeStage:
            def __init__(self, prims):
                self._prims = prims

            def TraverseAll(self):
                return self._prims

        m0_f0 = _FakePrim("/World/Flag", "Mesh", [(0.0, 0.0, 0.0), (1.0, 0.0, 0.5)])
        cam_f0 = _FakePrim("/World/Cam", "Camera")
        state0 = bench_metalfx.author_deform_delta_primvar_on_stage(_FakeStage([m0_f0, cam_f0]), None)
        self.assertIn("silica_dP", m0_f0.primvars)
        self.assertEqual(m0_f0.primvars["silica_dP"].interp, "vertex")
        self.assertEqual(m0_f0.primvars["silica_dP"].value, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
        self.assertEqual(cam_f0.primvars, {})

        m0_f1 = _FakePrim("/World/Flag", "Mesh", [(0.1, 0.0, 0.0), (1.0, -0.2, 0.7)])
        bench_metalfx.author_deform_delta_primvar_on_stage(_FakeStage([m0_f1]), state0)
        pv1 = m0_f1.primvars["silica_dP"]
        self.assertEqual(pv1.interp, "vertex")
        self.assertAlmostEqual(pv1.value[0][0], -0.1, places=6)
        self.assertAlmostEqual(pv1.value[1][1], 0.2, places=6)
        self.assertAlmostEqual(pv1.value[1][2], -0.2, places=6)

    def test_deforming_variants_subdiv_and_displaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdiv_stages = bench_metalfx.write_deforming_orbit_test_stages(
                root / "subdiv", num_frames=3, variant="subdiv"
            )
            self.assertEqual(len(subdiv_stages), 3)
            self.assertEqual(subdiv_stages[0]["deforming_variant"], "subdiv")
            subdiv_text = Path(subdiv_stages[0]["usd"]).read_text(encoding="utf-8")
            self.assertNotIn("timeSamples", subdiv_text)
            self.assertIn('subdivisionScheme = "catmullClark"', subdiv_text)
            self.assertIn("primvars:cycles:subdivision:level = 2", subdiv_text)
            self.assertIn('def Mesh "DeformingUniformFlag"', subdiv_text)
            self.assertIn("primvars:cycles:subdivision:uniform = 1", subdiv_text)

            disp_stages = bench_metalfx.write_deforming_orbit_test_stages(
                root / "displaced", num_frames=3, variant="displaced"
            )
            self.assertEqual(len(disp_stages), 3)
            self.assertEqual(disp_stages[0]["deforming_variant"], "displaced")
            disp_text = Path(disp_stages[0]["usd"]).read_text(encoding="utf-8")
            self.assertNotIn("timeSamples", disp_text)
            self.assertIn('info:id = "cycles:displacement"', disp_text)
            self.assertIn('silica:displacement_method = "true"', disp_text)
            self.assertIn("outputs:cycles:displacement.connect", disp_text)

            with self.assertRaises(ValueError):
                bench_metalfx.write_deforming_orbit_test_stages(root / "bad", num_frames=2, variant="bogus")

    def test_mfxm_motion_vector_error_and_reset_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = Path(tmp) / "ref"
            cand_dir = Path(tmp) / "cand"
            ref_dir.mkdir()
            cand_dir.mkdir()

            # Frame 0 has should_reset (flags & 1) -> must be skipped even with huge difference.
            _write_mfxm(ref_dir / "motion_f0000.mfxm", 2, 2, [(5.0, 0.0)] * 4, [0.5] * 4, flags=1, frame_index=0)
            _write_mfxm(cand_dir / "motion_f0000.mfxm", 2, 2, [(0.0, 0.0)] * 4, [0.5] * 4, flags=5, frame_index=0)

            # Frame 1: 2x2 image, 2 foreground pixels (depth > 0) and 2 sky pixels (depth == 0).
            # Sky matches exactly (0 px error); foreground differs by (0.3, 0.4) -> 0.5 px error.
            _write_mfxm(
                ref_dir / "motion_f0001.mfxm",
                2,
                2,
                [(1.0, 2.0), (1.0, 2.0), (3.0, -1.0), (3.0, -1.0)],
                [0.4, 0.6, 0.0, 0.0],
                flags=0,
                frame_index=1,
            )
            _write_mfxm(
                cand_dir / "motion_f0001.mfxm",
                2,
                2,
                [(1.3, 2.4), (1.3, 2.4), (3.0, -1.0), (3.0, -1.0)],
                [0.4, 0.6, 0.0, 0.0],
                flags=6,
                frame_index=1,
            )

            # Frame 2: one non-finite pixel must be excluded from valid pixels.
            _write_mfxm(
                ref_dir / "motion_f0002.mfxm",
                2,
                2,
                [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (float("nan"), 0.0)],
                [0.5, 0.5, 0.0, 0.5],
                flags=0,
                frame_index=2,
            )
            _write_mfxm(
                cand_dir / "motion_f0002.mfxm",
                2,
                2,
                [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
                [0.5, 0.5, 0.0, 0.5],
                flags=6,
                frame_index=2,
            )

            parsed = bench_metalfx.read_mfxm_file(cand_dir / "motion_f0001.mfxm")
            self.assertFalse(parsed["should_reset"])
            self.assertTrue(parsed["use_cam_reproj"])
            self.assertTrue(parsed["has_deform_aov"])

            summary = bench_metalfx.compare_motion_dump_dirs(ref_dir, cand_dir)
            self.assertEqual(summary["frames_compared"], 2)
            self.assertNotIn("f000", summary["per_frame"])
            self.assertIn("f001", summary["per_frame"])
            self.assertIn("f002", summary["per_frame"])
            self.assertEqual(summary["per_frame"]["f002"]["valid_pixels"], 3)
            # Frame 1: mean across 4 px = (0.5 + 0.5 + 0 + 0) / 4 = 0.25 px; FG mean = 0.5 px.
            self.assertAlmostEqual(summary["per_frame"]["f001"]["mean_epe_px"], 0.25, places=2)
            self.assertAlmostEqual(summary["per_frame"]["f001"]["fg_mean_epe_px"], 0.5, places=2)
            # Overall weighted: total error = 1.0 over 7 valid px; FG error = 1.0 over 4 FG px.
            self.assertAlmostEqual(summary["mean_epe_px"], 1.0 / 7.0, places=2)
            self.assertAlmostEqual(summary["fg_mean_epe_px"], 0.25, places=2)

    def test_parse_deform_aov_sync_log_and_format_table(self) -> None:
        log = "\n".join([
            "some unrelated stderr line",
            "[silica_deform_aov] mesh=/World/DeformingFlag sync_ms=4.500 topo_ms=2.000 pts_ms=1.000 "
            "nrm_ms=0.500 primvar_ms=1.000 forced_rebuild=1 subdiv=1 uniform_cage=0 true_disp=0 rebuild=1",
            "[silica_deform_aov] mesh=/World/DeformingFlag sync_ms=3.500 topo_ms=1.800 pts_ms=0.700 "
            "nrm_ms=0.400 primvar_ms=0.600 forced_rebuild=1 subdiv=1 uniform_cage=0 true_disp=0 rebuild=1",
            "[silica_deform_aov] mesh=/World/Ground sync_ms=0.200 topo_ms=0.000 pts_ms=0.000 "
            "nrm_ms=0.000 primvar_ms=0.200 forced_rebuild=0 subdiv=0 uniform_cage=0 true_disp=0 rebuild=0",
        ])
        parsed = bench_metalfx.parse_deform_aov_sync_log(log)
        self.assertEqual(parsed["entry_count"], 3)
        self.assertEqual(parsed["forced_rebuild_count"], 2)
        flag_info = parsed["by_mesh"]["/World/DeformingFlag"]
        self.assertEqual(flag_info["sync_count"], 2)
        self.assertEqual(flag_info["forced_rebuilds"], 2)
        self.assertTrue(flag_info["subdiv"])
        self.assertAlmostEqual(flag_info["warm_mean_sync_ms"], 3.5, places=3)

        table = bench_metalfx._format_table({
            "width": 960,
            "height": 540,
            "frames": 30,
            "ref_spp": 128,
            "deforming_test": True,
            "deforming_variant": "subdiv",
            "history_frames": [5, 10, 20],
            "cases": {
                "metalfx_1.5x_1spp_deformaov": {
                    "cold_frame0_ms": 210.0,
                    "warm_mean_ms": 72.0,
                    "warm_median_ms": 71.5,
                    "warm_p95_ms": 76.0,
                    "warm_path_trace_mean_ms": 40.0,
                    "mae_history": {"f005": 0.0032, "f010": 0.0029, "f020": 0.0026},
                    "mae_steady_mid_frame": 0.0028,
                    "mae_last_frame_ghosting": 0.0021,
                }
            },
            "motion_vector_errors": {
                "metalfx_1.5x_1spp_deformaov": {
                    "frames_compared": 29,
                    "mean_epe_px": 0.0812,
                    "fg_mean_epe_px": 0.1245,
                    "p95_epe_px_median": 0.2100,
                    "max_epe_px": 1.4500,
                }
            },
            "deform_aov_sync": parsed,
        })
        self.assertIn("[deforming-test:subdiv]", table)
        self.assertIn("Motion Vector Endpoint Error", table)
        self.assertIn("0.0812", table)
        self.assertIn("Deform-AOV Mesh Sync", table)
        self.assertIn("/World/DeformingFlag [subdiv]", table)

    def test_build_deform_aov_orbit_with_real_pxr_if_available(self) -> None:
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("pxr not available in system python3")

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            vp_stages = bench_metalfx.write_deforming_orbit_test_stages(
                work_dir, num_frames=3, variant="poly"
            )
            authored = bench_metalfx.build_deform_aov_orbit_from_stages(vp_stages, work_dir)
            self.assertEqual(len(authored), 3)

            s0 = Usd.Stage.Open(authored[0]["usd"])
            s1 = Usd.Stage.Open(authored[1]["usd"])
            p0 = s0.GetPrimAtPath("/World/DeformingFlag")
            p1 = s1.GetPrimAtPath("/World/DeformingFlag")
            pv0 = UsdGeom.PrimvarsAPI(p0).GetPrimvar("silica_dP")
            pv1 = UsdGeom.PrimvarsAPI(p1).GetPrimvar("silica_dP")
            self.assertTrue(pv0.IsDefined())
            self.assertTrue(pv1.IsDefined())
            self.assertEqual(pv0.GetInterpolation(), UsdGeom.Tokens.vertex)
            self.assertEqual(pv1.GetInterpolation(), UsdGeom.Tokens.vertex)

            pts0 = p0.GetAttribute("points").Get()
            pts1 = p1.GetAttribute("points").Get()
            d0 = pv0.Get()
            d1 = pv1.Get()
            self.assertEqual(len(d0), len(pts0))
            self.assertEqual(len(d1), len(pts1))
            # Frame 0 delta is identically zero.
            self.assertTrue(all(v[0] == 0.0 and v[1] == 0.0 and v[2] == 0.0 for v in d0))
            # Frame 1 delta matches P0 - P1.
            max_err = max(
                math.hypot(d1[i][0] - (pts0[i][0] - pts1[i][0]),
                           math.hypot(d1[i][1] - (pts0[i][1] - pts1[i][1]),
                                      d1[i][2] - (pts0[i][2] - pts1[i][2])))
                for i in range(len(pts1))
            )
            self.assertLess(max_err, 1e-5)


if __name__ == "__main__":
    unittest.main()
