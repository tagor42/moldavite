/* Pure-C++ unit tests for MayaHydra's SilicaDeformDeltaTracker (silicaDeformDelta.h).
 *
 * Build & run standalone (no Maya/USD SDK required):
 *   MH=src/maya-hydra-src/lib/mayaHydra/hydraExtensions
 *   clang++ -std=c++17 -O2 -Wall -Wextra -I$MH/adapters \
 *     tests/test_silica_deform_delta.cpp -o /tmp/test_silica_deform_delta && /tmp/test_silica_deform_delta
 */

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

#include "silicaDeformDelta.h"

namespace {

struct Vec3 {
  float v[3];
  Vec3() : v{0.0f, 0.0f, 0.0f} {}
  Vec3(float x, float y, float z) : v{x, y, z} {}
  float operator[](size_t i) const { return v[i]; }
  float &operator[](size_t i) { return v[i]; }
  Vec3 operator-(const Vec3 &o) const { return Vec3(v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2]); }
};

using Tracker = SilicaDeform::SilicaDeformDeltaTracker<Vec3, std::vector<Vec3>>;

static bool near_f(float a, float b, float tol = 1e-6f)
{
  return std::fabs(a - b) <= tol;
}

static void assert_all_zero(const std::vector<Vec3> &arr, size_t expected_size)
{
  assert(arr.size() == expected_size);
  for (const Vec3 &p : arr) {
    assert(p[0] == 0.0f && p[1] == 0.0f && p[2] == 0.0f);
  }
}

static void test_static_mesh_never_deforms()
{
  Tracker t;
  const std::vector<Vec3> pts = {Vec3(1, 2, 3), Vec3(4, 5, 6)};
  auto r1 = t.Update(1.0, pts);
  assert(!r1.becameDeforming && !r1.hasNonZeroDelta);
  assert(t.HasCurrent() && !t.HasEverDeformed() && t.Delta().empty());

  auto r2 = t.Update(2.0, pts);
  assert(!r2.becameDeforming && !r2.hasNonZeroDelta);
  assert(!t.HasEverDeformed() && t.Delta().empty());

  auto r3 = t.Update(10.0, pts);
  assert(!r3.becameDeforming && !r3.hasNonZeroDelta);
  assert(!t.HasEverDeformed() && t.Delta().empty());
}

static void test_forward_reverse_same_jump_and_topology()
{
  Tracker t;
  const std::vector<Vec3> p1 = {Vec3(0, 0, 0), Vec3(1, 0, 0)};
  const std::vector<Vec3> p2 = {Vec3(0.5f, 0, 0), Vec3(1.5f, -0.25f, 0)};
  const std::vector<Vec3> p3 = {Vec3(1.0f, 0, 0), Vec3(2.0f, -0.5f, 0)};

  /* First read: no delta, not deforming yet. */
  auto r1 = t.Update(1.0, p1);
  assert(!r1.becameDeforming && !r1.hasNonZeroDelta && !t.HasEverDeformed());

  /* +1 frame step: previous minus current, becomes deforming. */
  auto r2 = t.Update(2.0, p2);
  assert(r2.becameDeforming && r2.hasNonZeroDelta && t.HasEverDeformed());
  assert(t.Delta().size() == 2);
  assert(near_f(t.Delta()[0][0], -0.5f) && near_f(t.Delta()[0][1], 0.0f));
  assert(near_f(t.Delta()[1][0], -0.5f) && near_f(t.Delta()[1][1], 0.25f));

  /* Same time re-read: delta must be all zeros. */
  auto r2_same = t.Update(2.0, p2);
  assert(!r2_same.becameDeforming && !r2_same.hasNonZeroDelta);
  assert_all_zero(t.Delta(), 2);

  /* -1 frame step (reverse playback 2 -> 1): prev(p2) - curr(p1). */
  auto r_rev = t.Update(1.0, p1);
  assert(!r_rev.becameDeforming && r_rev.hasNonZeroDelta);
  assert(near_f(t.Delta()[0][0], 0.5f));
  assert(near_f(t.Delta()[1][0], 0.5f) && near_f(t.Delta()[1][1], -0.25f));

  /* Time jump (1 -> 3, dt = 2): delta must be all zeros. */
  auto r_jump = t.Update(3.0, p3);
  assert(!r_jump.becameDeforming && !r_jump.hasNonZeroDelta);
  assert_all_zero(t.Delta(), 2);

  /* Subsequent +1 step where mesh stops moving (3 -> 4, identical points): zeros. */
  auto r_stop = t.Update(4.0, p3);
  assert(!r_stop.becameDeforming && !r_stop.hasNonZeroDelta);
  assert_all_zero(t.Delta(), 2);

  /* Topology change (vertex count 2 -> 3 at +1 step 4 -> 5): zeros resized to 3. */
  const std::vector<Vec3> p_topo = {Vec3(1, 0, 0), Vec3(2, 0, 0), Vec3(3, 0, 0)};
  auto r_topo = t.Update(5.0, p_topo);
  assert(!r_topo.becameDeforming && !r_topo.hasNonZeroDelta);
  assert_all_zero(t.Delta(), 3);

  /* Reset clears history and deforming flag. */
  t.Reset();
  assert(!t.HasCurrent() && !t.HasEverDeformed() && !t.HasNonZeroDelta() && t.Delta().empty());
}

static void test_time_jump_first_deformation_registers_descriptor_with_zero_delta()
{
  Tracker t;
  const std::vector<Vec3> p1 = {Vec3(0, 0, 0)};
  const std::vector<Vec3> p10 = {Vec3(2, 0, 0)};
  const std::vector<Vec3> p11 = {Vec3(2.2f, 0, 0)};

  t.Update(1.0, p1);
  auto r10 = t.Update(10.0, p10);
  assert(r10.becameDeforming && !r10.hasNonZeroDelta && t.HasEverDeformed());
  assert_all_zero(t.Delta(), 1);

  auto r11 = t.Update(11.0, p11);
  assert(!r11.becameDeforming && r11.hasNonZeroDelta);
  assert(near_f(t.Delta()[0][0], -0.2f));
}

}  // namespace

int main()
{
  test_static_mesh_never_deforms();
  test_forward_reverse_same_jump_and_topology();
  test_time_jump_first_deformation_registers_descriptor_with_zero_delta();
  std::printf("test_silica_deform_delta: all checks passed\n");
  return 0;
}
