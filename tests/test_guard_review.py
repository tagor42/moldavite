"""P1.4 Guard Review behavioral regression tests for Moldavite's Hydra scene index and Cycles/MayaHydra patches.

Compiles and executes the actual guarded C++ functions extracted verbatim from the patches
under AddressSanitizer + UndefinedBehaviorSanitizer:
1. `upscale_nearest` from `hdcycles-viewport.patch` (`src/hydra/output_driver.cpp`):
   verifies `src_w == 0` / `src_h == 0` with positive destination, `dst_w == 0`, null pointers,
   `channels == 0`, and valid 2x2 -> 4x4 upscaling.
2. `ConvertDepthToWindow` and both `copy_tile` depth-conversion blocks from `hdcycles-viewport.patch`:
   verifies `session == nullptr`, `session->scene == nullptr` (must not dereference `->camera`),
   `session->scene->camera == nullptr`, and valid perspective + orthographic depth conversion.
3. `SilicaDeformDeltaTracker` from `mayahydra-silica.patch`:
   verifies zero-vertex meshes, topology changes, and time jumps.
4. `silica_scene_index.cpp` `silica_hd_describe(which=1)` and `GetPrim` empty/null input scene logic
   compiled and executed with a minimal Hydra stub.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_INDEX_CPP = REPO_ROOT / "hydra" / "silica_scene_index.cpp"
MAYAHYDRA_PATCH = REPO_ROOT / "spike" / "mayahydra" / "mayahydra-silica.patch"
HDCYCLES_PATCH = REPO_ROOT / "spike" / "cycles" / "hdcycles-viewport.patch"


def _extract_new_file_from_patch(patch_path: Path, rel_path: str) -> str:
    text = patch_path.read_text(encoding="utf-8", errors="replace")
    marker = f"+++ b/{rel_path}\n"
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError(f"{rel_path} not found in {patch_path.name}")
    rest = text[idx + len(marker):]
    next_diff = rest.find("\ndiff --git ")
    chunk = rest[:next_diff] if next_diff >= 0 else rest
    out_lines = []
    for line in chunk.splitlines():
        if line.startswith("@@"):
            continue
        if line.startswith("+"):
            out_lines.append(line[1:])
    return "\n".join(out_lines) + "\n"


def _extract_added_function_from_patch(patch_path: Path, rel_path: str, signature_prefix: str) -> str:
    """Extract a complete C++ function added in `patch_path` for `rel_path`."""
    text = patch_path.read_text(encoding="utf-8", errors="replace")
    marker = f"+++ b/{rel_path}\n"
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError(f"{rel_path} not found in {patch_path.name}")
    rest = text[idx + len(marker):]
    next_diff = rest.find("\ndiff --git ")
    chunk = rest[:next_diff] if next_diff >= 0 else rest
    lines = []
    for raw in chunk.splitlines():
        if raw.startswith("@@") or raw.startswith("-"):
            continue
        lines.append(raw[1:] if raw.startswith(("+", " ")) else raw)
    joined = "\n".join(lines)
    start = joined.find(signature_prefix)
    if start < 0:
        raise AssertionError(f"{signature_prefix!r} not found in {rel_path}")
    brace_open = joined.find("{", start)
    depth = 0
    for pos in range(brace_open, len(joined)):
        ch = joined[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return joined[start:pos + 1]
    raise AssertionError(f"Unclosed braces for {signature_prefix!r}")


def _extract_depth_guard_blocks_from_patch(patch_path: Path) -> list[str]:
    """Extract all `if (...HdAovTokens->depth...) { ConvertDepthToWindow(...); }` blocks from output_driver.cpp."""
    text = patch_path.read_text(encoding="utf-8", errors="replace")
    marker = "+++ b/src/hydra/output_driver.cpp\n"
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError("src/hydra/output_driver.cpp not found in hdcycles-viewport.patch")
    rest = text[idx + len(marker):]
    next_diff = rest.find("\ndiff --git ")
    chunk = rest[:next_diff] if next_diff >= 0 else rest
    added = "\n".join(line[1:] for line in chunk.splitlines() if line.startswith("+"))
    blocks = re.findall(
        r"if\s*\([^\n]*HdAovTokens->depth[^\n]*\)\s*\{\s*ConvertDepthToWindow\([^;]+;\s*\}",
        added,
        flags=re.DOTALL,
    )
    if len(blocks) < 2:
        raise AssertionError(f"Expected 2 depth conversion blocks in output_driver.cpp, found {len(blocks)}")
    return blocks


def _compile_and_run_cpp(source: str, extra_files: dict[str, str] | None = None) -> None:
    clangxx = shutil.which("clang++") or shutil.which("c++")
    if not clangxx:
        raise unittest.SkipTest("C++ compiler not available")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for name, content in (extra_files or {}).items():
            (td_path / name).write_text(content, encoding="utf-8")
        src_file = td_path / "test_harness.cpp"
        bin_file = td_path / "test_harness"
        src_file.write_text(source, encoding="utf-8")
        comp = subprocess.run(
            [
                clangxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-I", str(td_path),
                str(src_file), "-o", str(bin_file),
            ],
            capture_output=True, text=True,
        )
        if comp.returncode != 0:
            raise AssertionError(f"C++ compile failed:\n{comp.stderr}\n--- SOURCE ---\n{source}")
        run = subprocess.run([str(bin_file)], capture_output=True, text=True)
        if run.returncode != 0:
            raise AssertionError(f"C++ test binary failed (rc={run.returncode}):\n{run.stderr}\n{run.stdout}")


class GuardReviewTests(unittest.TestCase):
    def test_upscale_nearest_guards_zero_source_and_destination_sizes_under_asan(self):
        upscale_fn = _extract_added_function_from_patch(
            HDCYCLES_PATCH, "src/hydra/output_driver.cpp", "void upscale_nearest("
        )
        harness = f"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ccl {{
inline int metalfx_nearest_index(int dst_idx, int src_size, int dst_size) {{
  float u = (float(dst_idx) + 0.5f) * float(src_size) / float(dst_size);
  int idx = int(std::floor(u));
  return std::min(std::max(idx, 0), src_size - 1);
}}
}}  // namespace ccl

{upscale_fn}

int main() {{
  // 1. src_w == 0 with positive dst_w (previously indexed src_w - 1 == -1 -> OOB crash)
  std::vector<float> src(4, 1.0f);
  std::vector<float> dst(4 * 4 * 3, -42.0f);
  upscale_nearest(src.data(), 0, 4, dst.data(), 4, 4, 3, false);
  upscale_nearest(src.data(), 0, 4, dst.data(), 4, 4, 3, true);
  assert(dst[0] == -42.0f);

  // 2. src_h == 0 with positive dst_h
  upscale_nearest(src.data(), 4, 0, dst.data(), 4, 4, 3, false);
  upscale_nearest(src.data(), 4, 0, dst.data(), 4, 4, 3, true);
  assert(dst[0] == -42.0f);

  // 3. dst_w == 0 or dst_h == 0 or channels == 0 or null pointers
  upscale_nearest(src.data(), 2, 2, dst.data(), 0, 4, 3, false);
  upscale_nearest(src.data(), 2, 2, dst.data(), 4, 0, 3, false);
  upscale_nearest(src.data(), 2, 2, dst.data(), 4, 4, 0, false);
  upscale_nearest(nullptr, 2, 2, dst.data(), 4, 4, 3, false);
  upscale_nearest(src.data(), 2, 2, nullptr, 4, 4, 3, false);

  // 4. Valid 2x2 -> 4x4 upscale (both modes)
  const float src2x2[4] = {{10.0f, 20.0f, 30.0f, 40.0f}};
  std::vector<float> out(16, 0.0f);
  upscale_nearest(src2x2, 2, 2, out.data(), 4, 4, 1, false);
  assert(out[0] == 10.0f && out[1] == 10.0f && out[2] == 20.0f && out[3] == 20.0f);
  assert(out[12] == 30.0f && out[15] == 40.0f);
  upscale_nearest(src2x2, 2, 2, out.data(), 4, 4, 1, true);
  assert(out[0] == 10.0f && out[3] == 20.0f && out[12] == 30.0f && out[15] == 40.0f);
  return 0;
}}
"""
        _compile_and_run_cpp(harness)

    def test_depth_conversion_guards_null_session_scene_and_camera_under_asan(self):
        convert_fn = _extract_added_function_from_patch(
            HDCYCLES_PATCH, "src/hydra/output_driver.cpp", "static void ConvertDepthToWindow("
        )
        blocks = _extract_depth_guard_blocks_from_patch(HDCYCLES_PATCH)
        harness = f"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

enum CameraType {{ CAMERA_PERSPECTIVE = 0, CAMERA_ORTHOGRAPHIC = 1 }};

struct Camera {{
  float nearclip = 0.1f;
  float farclip = 100.0f;
  CameraType type = CAMERA_PERSPECTIVE;
  float get_nearclip() const {{ return nearclip; }}
  float get_farclip() const {{ return farclip; }}
  CameraType get_camera_type() const {{ return type; }}
}};

struct Scene {{
  Camera *camera = nullptr;
}};

struct Session {{
  Scene *scene = nullptr;
}};

struct RenderParam {{
  Session *session = nullptr;
}};

struct AovTokens {{
  int depth = 7;
}};
static AovTokens HdAovTokensVal;
static AovTokens *HdAovTokens = &HdAovTokensVal;

struct AovBinding {{
  int aovName = 7;
}};

struct Int2 {{
  int x = 2;
  int y = 2;
}};

struct Tile {{
  Int2 size{{2, 2}};
}};

{convert_fn}

static void run_direct_path(RenderParam *_renderParam, const AovBinding &aovBinding,
                            size_t channels, float *data, const Tile &tile) {{
  {blocks[0]}
}}

static void run_buffered_path(RenderParam *_renderParam, const AovBinding &aovBinding,
                              size_t channels, std::vector<float> &pixels, const Int2 &pass_size) {{
  {blocks[1]}
}}

int main() {{
  AovBinding binding;
  Tile tile;
  Int2 pass_size{{2, 2}};
  std::vector<float> depth = {{0.1f, 10.0f, 100.0f, 1e10f}};

  // 1. session == nullptr
  RenderParam rp_null_session{{nullptr}};
  run_direct_path(&rp_null_session, binding, 1, depth.data(), tile);
  run_buffered_path(&rp_null_session, binding, 1, depth, pass_size);
  assert(depth[1] == 10.0f);

  // 2. session != nullptr, session->scene == nullptr (previously crashed dereferencing ->camera)
  Session sess_null_scene{{nullptr}};
  RenderParam rp_null_scene{{&sess_null_scene}};
  run_direct_path(&rp_null_scene, binding, 1, depth.data(), tile);
  run_buffered_path(&rp_null_scene, binding, 1, depth, pass_size);
  assert(depth[1] == 10.0f);

  // 3. session->scene != nullptr, camera == nullptr
  Scene scene_null_cam{{nullptr}};
  Session sess_null_cam{{&scene_null_cam}};
  RenderParam rp_null_cam{{&sess_null_cam}};
  run_direct_path(&rp_null_cam, binding, 1, depth.data(), tile);
  run_buffered_path(&rp_null_cam, binding, 1, depth, pass_size);
  assert(depth[1] == 10.0f);

  // 4. Valid perspective camera: converts camera-space Z into [0, 1] window depth
  Camera cam{{0.1f, 100.0f, CAMERA_PERSPECTIVE}};
  Scene scene_ok{{&cam}};
  Session sess_ok{{&scene_ok}};
  RenderParam rp_ok{{&sess_ok}};
  std::vector<float> d1 = {{0.1f, 10.0f, 100.0f, 1e10f}};
  run_direct_path(&rp_ok, binding, 1, d1.data(), tile);
  assert(std::fabs(d1[0] - 0.0f) < 1e-5f);
  assert(d1[1] > 0.9f && d1[1] < 1.0f);
  assert(std::fabs(d1[2] - 1.0f) < 1e-5f);
  assert(std::fabs(d1[3] - 1.0f) < 1e-5f);

  // 5. Valid orthographic camera via buffered path
  Camera ortho{{1.0f, 11.0f, CAMERA_ORTHOGRAPHIC}};
  Scene scene_ortho{{&ortho}};
  Session sess_ortho{{&scene_ortho}};
  RenderParam rp_ortho{{&sess_ortho}};
  std::vector<float> d2 = {{1.0f, 6.0f, 11.0f, 1e10f}};
  run_buffered_path(&rp_ortho, binding, 1, d2, pass_size);
  assert(std::fabs(d2[0] - 0.0f) < 1e-5f);
  assert(std::fabs(d2[1] - 0.5f) < 1e-5f);
  assert(std::fabs(d2[2] - 1.0f) < 1e-5f);
  assert(std::fabs(d2[3] - 1.0f) < 1e-5f);
  return 0;
}}
"""
        _compile_and_run_cpp(harness)

    def test_silica_scene_index_describe_and_get_prim_guard_empty_or_null_inputs_under_asan(self):
        src = SCENE_INDEX_CPP.read_text(encoding="utf-8")
        # Extract the actual `if (which == 1)` block from silica_hd_describe and the `else` block in GetPrim
        m_desc = re.search(
            r"if\s*\(\s*which\s*==\s*1\s*\)\s*\{.*?\}\s*else\s*\{.*?\}",
            src,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m_desc, "which == 1 branch not found in silica_scene_index.cpp")
        m_getprim = re.search(
            r"if\s*\(\s*ownPrim\s*\)\s*\{.*?\}\s*else\s*\{(.*?)\}",
            src,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m_getprim, "GetPrim input branch not found in silica_scene_index.cpp")
        getprim_else = m_getprim.group(1)

        harness = f"""
#include <cassert>
#include <memory>
#include <string>
#include <vector>

struct HdSceneIndexPrim {{
  std::string primType;
  void *dataSource = nullptr;
}};

struct FakeInputScene {{
  HdSceneIndexPrim GetPrim(const std::string &p) const {{
    return HdSceneIndexPrim{{"mesh", reinterpret_cast<void *>(static_cast<size_t>(1) + p.size())}};
  }}
}};

using HdSceneIndexBaseRefPtr = std::shared_ptr<FakeInputScene>;

struct FakeIndex {{
  std::vector<HdSceneIndexBaseRefPtr> inputs;
  HdSceneIndexBaseRefPtr single_input;

  std::vector<HdSceneIndexBaseRefPtr> GetInputScenes() const {{ return inputs; }}
  HdSceneIndexBaseRefPtr _GetInputSceneIndex() const {{ return single_input; }}

  HdSceneIndexPrim GetPrim(const std::string &path) const {{
    HdSceneIndexPrim prim;
    {getprim_else}
    return prim;
  }}
}};

static HdSceneIndexPrim run_describe_branch(FakeIndex *index, int which, const std::string &root) {{
  HdSceneIndexPrim prim;
  {m_desc.group(0)}
  return prim;
}}

int main() {{
  FakeIndex idx;
  // 1. Empty GetInputScenes() with which == 1: must return empty prim, no crash
  HdSceneIndexPrim p1 = run_describe_branch(&idx, 1, "/Mesh");
  assert(p1.primType.empty() && p1.dataSource == nullptr);

  // 2. Non-empty GetInputScenes() with null front() pointer: must return empty prim, no crash
  idx.inputs.push_back(nullptr);
  HdSceneIndexPrim p2 = run_describe_branch(&idx, 1, "/Mesh");
  assert(p2.primType.empty() && p2.dataSource == nullptr);

  // 3. GetPrim with null _GetInputSceneIndex(): must return empty prim, no crash
  HdSceneIndexPrim p3 = run_describe_branch(&idx, 0, "/Mesh");
  assert(p3.primType.empty() && p3.dataSource == nullptr);

  // 4. Valid input scene returns the prim
  auto valid = std::make_shared<FakeInputScene>();
  idx.inputs[0] = valid;
  idx.single_input = valid;
  HdSceneIndexPrim p4 = run_describe_branch(&idx, 1, "/Mesh");
  assert(p4.primType == "mesh" && p4.dataSource != nullptr);
  HdSceneIndexPrim p5 = run_describe_branch(&idx, 0, "/Mesh");
  assert(p5.primType == "mesh" && p5.dataSource != nullptr);
  return 0;
}}
"""
        _compile_and_run_cpp(harness)

    def test_silica_deform_delta_tracker_handles_zero_vertices_and_topology_changes(self):
        header = _extract_new_file_from_patch(
            MAYAHYDRA_PATCH, "lib/mayaHydra/hydraExtensions/adapters/silicaDeformDelta.h"
        )
        harness = r"""
#include <cassert>
#include <vector>
#include "silicaDeformDelta.h"

struct Vec3 {
    float v[3];
    Vec3(float x = 0, float y = 0, float z = 0) : v{x, y, z} {}
    float operator[](int i) const { return v[i]; }
    Vec3 operator-(const Vec3& o) const { return Vec3(v[0]-o.v[0], v[1]-o.v[1], v[2]-o.v[2]); }
};

int main() {
    SilicaDeform::SilicaDeformDeltaTracker<Vec3, std::vector<Vec3>> tracker;
    std::vector<Vec3> empty;
    auto r1 = tracker.Update(1.0, empty);
    assert(!r1.becameDeforming && !tracker.HasEverDeformed());
    auto r2 = tracker.Update(2.0, empty);
    assert(!r2.becameDeforming && !tracker.HasEverDeformed());

    std::vector<Vec3> p3 = {Vec3(0, 0, 0), Vec3(1, 0, 0)};
    auto r3 = tracker.Update(3.0, p3);
    assert(!r3.becameDeforming);
    std::vector<Vec3> p4 = {Vec3(0, 1, 0), Vec3(1, 0, 0)};
    auto r4 = tracker.Update(4.0, p4);
    assert(r4.becameDeforming && r4.hasNonZeroDelta && tracker.HasEverDeformed());
    assert(tracker.Delta().size() == 2);
    assert(tracker.Delta()[0][1] == -1.0f);

    auto r5 = tracker.Update(5.0, empty);
    assert(!r5.hasNonZeroDelta && tracker.Delta().empty());

    auto r6 = tracker.Update(10.0, p3);
    assert(!r6.hasNonZeroDelta && tracker.Delta().size() == 2);
    assert(tracker.Delta()[0][0] == 0.0f && tracker.Delta()[0][1] == 0.0f);
    return 0;
}
"""
        _compile_and_run_cpp(harness, extra_files={"silicaDeformDelta.h": header})


if __name__ == "__main__":
    unittest.main()
