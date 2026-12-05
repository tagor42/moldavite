"""Cycles viewport memory on large scenes (tests/test_mem_viewport.py).

Three separately switchable changes, each behind the viewport only:

A. Concurrent integrator states of a viewport session are capped at the device baseline
   (SILICA_VP_CONCURRENT_STATES_MAX=n overrides, 0 = Cycles' adaptive behaviour; the user's own
   CYCLES_CONCURRENT_STATES_MAX wins). hdcycles-viewport.patch: device/queue.{h,cpp},
   hydra/render_delegate.cpp, util/viewport_memory.h.
B. The tiled, mip-mapped .tx texture cache is generated for viewport sessions
   (SILICA_TX_CACHE: unset = one central folder ~/Library/Caches/Silica/cycles-tx, off, or another
   folder), at most SILICA_TX_JOBS (default 2) generations at a time. hydra/session.cpp,
   scene/image_oiio.cpp, util/viewport_memory.h. Displacement reads a .tx at its finest mip level
   (kernel/geom/shader_data.h), as the untiled final frame does.
C. hdCycles meshes that use only part of their point arrays (MayaHydra render items) keep only
   the used points (SILICA_VP_MESH_COMPACT=0 turns it off in a viewport session).
   cycles-final-driver.patch: hydra/mesh.cpp, hydra/mesh.h, hydra/mesh_compact.h (owned by that
   patch with mesh.cpp, which the viewport patch does not touch).

The pure parts are compiled and run standalone (tests/test_viewport_memory.cpp,
tests/test_mesh_compact.cpp, with the headers taken out of the patches); the rest is source checks
on the patches. The Metal side (memory in a real Maya, .tx generation in the viewport) is measured
in Maya (tests/gui_cycles_viewport.py).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
PROJECT = TESTS.parent
for path in (PROJECT / "maya_scripts", TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cycles_render  # noqa: E402

CYCLES_DIR = PROJECT / "spike" / "cycles"
VIEWPORT = CYCLES_DIR / "hdcycles-viewport.patch"
FINAL = CYCLES_DIR / "cycles-final-driver.patch"
BUILD_SCRIPT = CYCLES_DIR / "build-cycles-maya.zsh"

NEW_ENV = ("SILICA_VP_CONCURRENT_STATES_MAX", "SILICA_TX_CACHE", "SILICA_TX_JOBS", "SILICA_VP_MESH_COMPACT")


def sections(patch: Path) -> dict[str, str]:
    text = patch.read_text(encoding="utf-8")
    out = {}
    for part in re.split(r"(?m)^(?=diff --git )", text):
        if part.startswith("diff --git"):
            out[part.split()[2][2:]] = part
    return out


def added(section: str) -> str:
    return "\n".join(line[1:] for line in section.splitlines()
                     if line.startswith("+") and not line.startswith("+++"))


def result(section: str) -> str:
    """The new side of a patch section: its added and its context lines."""
    return "\n".join(line[1:] for line in section.splitlines()
                     if line[:1] in "+ " and not line.startswith("+++"))


def new_file(patch: Path, path: str) -> str:
    section = sections(patch)[path]
    assert "new file mode" in section, path
    return added(section) + "\n"


def run_standalone(test_cpp: str, headers: dict[str, str]) -> subprocess.CompletedProcess:
    compiler = shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        raise unittest.SkipTest("C++ compiler not available")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, content in headers.items():
            target = root / "src" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        binary = root / "test"
        compiled = subprocess.run(
            [compiler, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined",
             "-DCCL_NAMESPACE_BEGIN=namespace ccl {", "-DCCL_NAMESPACE_END=}",
             "-I", str(root / "src"), str(TESTS / test_cpp), "-o", str(binary)],
            capture_output=True, text=True)
        if compiled.returncode != 0:
            raise AssertionError(f"{test_cpp} did not compile:\n{compiled.stderr}")
        return subprocess.run([str(binary)], capture_output=True, text=True)


class StandaloneTests(unittest.TestCase):
    def test_viewport_memory_header(self):
        result = run_standalone("test_viewport_memory.cpp",
                                {"util/viewport_memory.h": new_file(VIEWPORT, "src/util/viewport_memory.h")})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("all tests passed", result.stdout)

    def test_mesh_compact_header(self):
        result = run_standalone("test_mesh_compact.cpp",
                                {"hydra/mesh_compact.h": new_file(FINAL, "src/hydra/mesh_compact.h")})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("all tests passed", result.stdout)


class StatesCapPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.viewport = sections(VIEWPORT)

    def test_cap_is_applied_before_the_environment_so_the_users_value_wins(self):
        source = result(self.viewport["src/device/queue.cpp"])
        self.assertIn("viewport_states_cap_apply(", source)
        self.assertIn('getenv("CYCLES_CONCURRENT_STATES_MAX") != nullptr', source)
        self.assertLess(source.index("viewport_states_cap_apply("),
                        source.index('env_override("CYCLES_CONCURRENT_STATES_BASELINE"'))
        self.assertIn("device_queue_set_concurrent_states_cap", added(self.viewport["src/device/queue.h"]))
        self.assertIn("std::atomic<int> g_states_cap{-1}", source)  # no cap unless a viewport sets one

    def test_only_a_viewport_session_sets_it(self):
        source = result(self.viewport["src/hydra/render_delegate.cpp"])
        self.assertIn('TfGetenv("SILICA_VP_CONCURRENT_STATES_MAX")', source)
        body = source[source.index("SessionParams GetSessionParams"):]
        self.assertIn("params.background = false;", body)
        self.assertLess(body.index("params.background = false;"), body.index("ApplyViewportStatesCap();"))
        # The final-frame driver builds its own background session and never reaches this.
        self.assertNotIn("SILICA_VP_CONCURRENT_STATES_MAX", added(sections(FINAL)["src/app/silica_cycles_render.cpp"]))


class TxCachePatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.viewport = sections(VIEWPORT)

    def test_session_params_follow_the_setting_for_viewport_sessions_only(self):
        section = self.viewport["src/hydra/session.cpp"]
        source = added(section)
        self.assertIn('viewport_tx_cache_parse(TfGetenv("SILICA_TX_CACHE"), TfGetenv("HOME"))', source)
        self.assertIn("if (sessionParams.background)", source)
        self.assertIn("params.auto_texture_cache = true;", source)
        self.assertIn("params.texture_cache_path = setting.path;", source)
        self.assertIn("new Session(params, ViewportSceneParams(params))", source)
        self.assertNotIn("new Session(params, SceneParams())", source)

    def test_the_default_is_the_central_cache_never_next_to_the_textures(self):
        header = new_file(VIEWPORT, "src/util/viewport_memory.h")
        self.assertIn('home + "/Library/Caches/Silica/cycles-tx"', header)
        # Unset without HOME is off, not Cycles' per texture default.
        self.assertIn("if (home.empty() || home[0] != '/')", header)
        self.assertNotIn("blender_tx\"", added(self.viewport["src/hydra/session.cpp"]).split("ViewportSceneParams(const")[1])

    def test_generation_is_limited_and_a_waiter_sees_the_cancel(self):
        source = added(self.viewport["src/scene/image_oiio.cpp"])
        self.assertIn('getenv("SILICA_TX_JOBS")', source)
        self.assertIn("viewport_tx_jobs_parse(", source)
        self.assertIn("const TxJobSlot slot(tx_job_limiter(), cancel);", source)
        # make_tx runs only inside an acquired slot; a cancelled wait is the cancelled path.
        body = result(self.viewport["src/scene/image_oiio.cpp"])
        self.assertLess(body.index("slot.acquired()"), body.index("make_tx("))
        self.assertIn("params.metadata_incomplete = true;", body)

    def test_displacement_reads_the_finest_mip_level(self):
        # Upstream gives displacement the triangle's size as its texture footprint; with .tx files
        # (the viewport) that read a coarser mip level than the untiled final frame and the GUI
        # gate's displaced look failed (pixels within 10%: 0.88 against 0.9999 without .tx).
        section = self.viewport["src/kernel/geom/shader_data.h"]
        # One hunk, inside the displacement set-up (its function name is in the hunk header).
        self.assertEqual(section.count("\n@@ "), 1)
        self.assertIn("@@ ccl_device void shader_setup_from_displace(", section)
        body = result(section)
        self.assertIn("sd->du = differential_zero();", body)
        self.assertIn("sd->dv = differential_zero();", body)
        self.assertIn("sd->dP = 0.5f * (len(sd->dPdu) + len(sd->dPdv));", body)
        self.assertNotIn("sd->du.dx = 1.0f;", body)

    def test_the_final_frame_driver_keeps_its_scene_parameters(self):
        final = sections(FINAL)
        self.assertNotIn("auto_texture_cache", added(final["src/app/silica_cycles_render.cpp"]))
        self.assertNotIn("SILICA_TX_CACHE", "".join(final.values()))
        self.assertNotIn("SILICA_TX_JOBS", "".join(final.values()))


class MeshCompactPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.final = sections(FINAL)
        cls.mesh = result(cls.final["src/hydra/mesh.cpp"])

    def test_it_lives_with_mesh_cpp_in_the_final_driver_patch_only(self):
        self.assertNotIn("src/hydra/mesh.cpp", sections(VIEWPORT))
        self.assertNotIn("src/hydra/mesh_compact.h", sections(VIEWPORT))
        self.assertIn("src/hydra/mesh_compact.h", self.final)

    def test_the_remap_is_built_with_the_topology_and_only_for_plain_triangle_meshes(self):
        # Every topology starts as the identity (subdivision, the uniform cage and Finalize reset it).
        self.assertEqual(self.mesh.count("_pointRemap.reset();"), 2)
        self.assertIn("_geom->clear(true);\n  _uniformCage.reset();\n  _pointRemap.reset();", self.mesh)
        # Built once, in the polygon (not subdivided) branch, after the triangles exist and before
        # the mesh is sized.
        self.assertEqual(self.mesh.count("mesh_point_remap_build("), 1)
        polygon = self.mesh[self.mesh.index("_util.ComputeTriangleIndices"):]
        self.assertLess(polygon.index("mesh_point_remap_build("), polygon.index("resize_mesh("))

    def test_points_and_vertex_arrays_gather_through_it(self):
        self.assertIn("mesh_point_remap_gather(", self.mesh)
        self.assertIn("FitVertexPrimvar(", self.mesh)
        # Motion steps use the same copy as the center points.
        self.assertIn("copyPoints(stepPoints[step]", self.mesh)
        # Face-varying, uniform and constant data stay as they are: only the vertex element.
        self.assertIn("element == ATTR_ELEMENT_VERTEX", self.mesh)
        self.assertIn("!subdivision && !_uniformCage", self.mesh)

    def test_the_switch_is_a_viewport_only_environment_variable(self):
        self.assertIn('TfGetenv("SILICA_VP_MESH_COMPACT") == "0"', self.mesh)
        self.assertIn("params.background", self.mesh)  # a background session always compacts

    def test_vertex_normals_keep_their_acceptance_rule(self):
        # The array must still match the topology's points; the remap only gathers.
        normals = self.mesh[self.mesh.index("The array must match the topology's points"):]
        self.assertIn("normals.size() != static_cast<size_t>(_topology.GetNumPoints())", normals)
        self.assertIn("normals[_pointRemap->used[i]]", normals)


class IsolationAndDocsTests(unittest.TestCase):
    def test_the_new_variables_never_reach_a_final_frame_render(self):
        for name in NEW_ENV:
            self.assertIn(name, cycles_render.VIEWPORT_ENV_KEYS)
        env = {name: "x" for name in NEW_ENV}
        env["SILICA_METALFX_FINAL_MODE"] = "accum"
        self.assertEqual(cycles_render.sanitize_final_env(env), {"SILICA_METALFX_FINAL_MODE": "accum"})

    def test_the_build_script_lists_the_features(self):
        header = BUILD_SCRIPT.read_text(encoding="utf-8").split("set -euo pipefail")[0]
        for name in NEW_ENV:
            self.assertIn(name, header)

    def test_the_patches_apply_in_order_without_overlap(self):
        self.assertEqual(set(sections(VIEWPORT)) & set(sections(FINAL)), set())


if __name__ == "__main__":
    unittest.main()
