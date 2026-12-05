/* SPDX-FileCopyrightText: 2026 Blender Foundation / Moldavite
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone unit tests for hydra/mesh_compact.h (the point compaction of hdCycles meshes that use
 * only part of their point arrays, MayaHydra render items). The header needs only the standard
 * library; it lives in cycles-final-driver.patch (tests/test_mem_viewport.py extracts it and runs
 * this file). By hand, with C = the patched Cycles source:
 *   clang++ -std=c++20 -O1 -Wall -Wextra -fsanitize=address,undefined \
 *     '-DCCL_NAMESPACE_BEGIN=namespace ccl {' '-DCCL_NAMESPACE_END=}' -I$C/src \
 *     tests/test_mesh_compact.cpp -o /tmp/test_mesh_compact && /tmp/test_mesh_compact
 */

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "hydra/mesh_compact.h"

using namespace ccl;

static int failures = 0;
#define CHECK(cond) \
  do { \
    if (!(cond)) { \
      std::printf("FAIL line %d: %s\n", __LINE__, #cond); \
      ++failures; \
    } \
  } while (0)

struct Vec3 {
  float x, y, z;
  bool operator==(const Vec3 &o) const
  {
    return x == o.x && y == o.y && z == o.z;
  }
};

/* A render item of a shape with `total` vertices: triangles over the vertices [first, first + n),
 * every vertex used (a strip). */
static std::vector<int> item_corners(const int first, const int n)
{
  std::vector<int> corners;
  for (int i = 0; i + 2 < n; ++i) {
    corners.push_back(first + i);
    corners.push_back(first + i + 1);
    corners.push_back(first + i + 2);
  }
  return corners;
}

static void test_identity_when_everything_is_used()
{
  const std::vector<int> corners = item_corners(0, 100);
  MeshPointRemap remap;
  std::vector<int> to_compact;
  CHECK(!mesh_point_remap_build(corners.data(), corners.size(), 100, remap, to_compact));
  CHECK(!remap.active() && remap.used.empty() && to_compact.empty());
}

static void test_thresholds()
{
  MeshPointRemap remap;
  std::vector<int> to_compact;
  /* 15 unused of 115: below the absolute minimum. */
  std::vector<int> corners = item_corners(0, 100);
  CHECK(!mesh_point_remap_build(corners.data(), corners.size(), 115, remap, to_compact));
  /* 16 unused of 1000: enough points but under 1/8 of the range. */
  corners = item_corners(0, 984);
  CHECK(!mesh_point_remap_build(corners.data(), corners.size(), 1000, remap, to_compact));
  /* 16 unused of 128: exactly 1/8 of the range and 16 points: compacted. */
  corners = item_corners(0, 112);
  CHECK(mesh_point_remap_build(corners.data(), corners.size(), 128, remap, to_compact));
  CHECK(remap.active() && remap.compact_size() == 112 && remap.num_points == 128);
  /* One short of 1/8 (15 of 128 would be under 16 anyway; 17 of 140: 17 * 8 = 136 < 140). */
  corners = item_corners(0, 123);
  CHECK(!mesh_point_remap_build(corners.data(), corners.size(), 140, remap, to_compact));
}

static void test_render_item_of_a_large_shape()
{
  /* A shape with 20000 vertices, the item uses 300 of them from the middle. */
  const int total = 20000;
  const std::vector<int> corners = item_corners(7000, 300);
  MeshPointRemap remap;
  std::vector<int> to_compact;
  CHECK(mesh_point_remap_build(corners.data(), corners.size(), 7300, remap, to_compact));
  /* num_points is what the caller passes (highest index + 1), not the whole array. */
  CHECK(remap.num_points == 7300);
  CHECK(remap.compact_size() == 300);
  CHECK(to_compact.size() == 7300);
  for (size_t i = 0; i < remap.used.size(); ++i) {
    CHECK(remap.used[i] == 7000 + int(i));  // ascending, order kept
  }
  CHECK(to_compact[0] == -1 && to_compact[6999] == -1 && to_compact[7000] == 0 &&
        to_compact[7299] == 299);

  /* Points and a second vertex array (normals) of the WHOLE shape. */
  std::vector<Vec3> points(total), normals(total);
  std::vector<float> weights(total);
  for (int i = 0; i < total; ++i) {
    points[i] = {float(i), float(i) * 2, float(i) * 3};
    normals[i] = {float(-i), 0.0f, 1.0f};
    weights[i] = float(i) * 0.5f;
  }
  std::vector<Vec3> p(remap.compact_size()), n(remap.compact_size());
  std::vector<float> w(remap.compact_size());
  mesh_point_remap_gather(remap, points.data(), p.data());
  mesh_point_remap_gather(remap, normals.data(), n.data());
  mesh_point_remap_gather(remap, weights.data(), w.data());

  /* Every triangle corner, through the compact index, finds the same vertex data as before. */
  for (const int c : corners) {
    const int cc = to_compact[size_t(c)];
    CHECK(cc >= 0 && size_t(cc) < p.size());
    CHECK(p[size_t(cc)] == points[size_t(c)]);
    CHECK(n[size_t(cc)] == normals[size_t(c)]);
    CHECK(w[size_t(cc)] == weights[size_t(c)]);
  }
}

static void test_scattered_and_shared_vertices()
{
  /* Corners in no particular order, repeated, with unused points in between and at the end of the
   * range: compact indices follow the original order of the used points. */
  const std::vector<int> corners = {900, 3, 900, 3, 17, 3, 500, 17, 900};
  MeshPointRemap remap;
  std::vector<int> to_compact;
  CHECK(mesh_point_remap_build(corners.data(), corners.size(), 901, remap, to_compact));
  CHECK((remap.used == std::vector<int>{3, 17, 500, 900}));
  CHECK(to_compact[3] == 0 && to_compact[17] == 1 && to_compact[500] == 2 && to_compact[900] == 3);
  CHECK(to_compact[4] == -1 && to_compact[899] == -1);
}

static void test_a_deforming_mesh_gathers_with_the_same_remap()
{
  const int total = 5000;
  const std::vector<int> corners = item_corners(100, 50);
  MeshPointRemap remap;
  std::vector<int> to_compact;
  CHECK(mesh_point_remap_build(corners.data(), corners.size(), 150, remap, to_compact));
  const size_t compact = remap.compact_size();
  std::vector<Vec3> dst(compact);
  for (int frame = 0; frame < 4; ++frame) {
    std::vector<Vec3> points(total);
    for (int i = 0; i < total; ++i) {
      points[size_t(i)] = {float(i + frame * 1000), float(frame), 0.0f};
    }
    mesh_point_remap_gather(remap, points.data(), dst.data());
    for (size_t i = 0; i < compact; ++i) {
      CHECK(dst[i] == points[size_t(remap.used[i])]);
    }
  }
}

static void test_invalid_input_leaves_the_identity()
{
  MeshPointRemap remap;
  std::vector<int> to_compact;
  /* A previous remap is cleared by a build that returns false. */
  const std::vector<int> good = item_corners(100, 50);
  CHECK(mesh_point_remap_build(good.data(), good.size(), 150, remap, to_compact));
  CHECK(remap.active());

  const std::vector<int> negative = {5, -1, 7};
  CHECK(!mesh_point_remap_build(negative.data(), negative.size(), 1000, remap, to_compact));
  CHECK(!remap.active() && remap.num_points == 0 && to_compact.empty());

  const std::vector<int> outside = {5, 1000, 7};
  CHECK(!mesh_point_remap_build(outside.data(), outside.size(), 1000, remap, to_compact));
  CHECK(!remap.active());

  CHECK(!mesh_point_remap_build(good.data(), 0, 150, remap, to_compact));
  CHECK(!mesh_point_remap_build(nullptr, 3, 150, remap, to_compact));
  CHECK(!mesh_point_remap_build(good.data(), good.size(), 0, remap, to_compact));
  CHECK(!mesh_point_remap_build(good.data(), good.size(), -5, remap, to_compact));
}

static void test_scene_scale_saving()
{
  /* 40 items of one shape with 4000 vertices each, every item's indices up to the end of its own
   * range of the shape's buffer (the highest index + 1 grows with the item number): the vertices
   * Cycles would allocate without the remap vs with it. */
  const int items = 40, per_item = 100, shape = items * 4000;
  size_t without = 0, with = 0;
  for (int k = 0; k < items; ++k) {
    const int first = (shape / items) * k;
    const std::vector<int> corners = item_corners(first, per_item);
    MeshPointRemap remap;
    std::vector<int> to_compact;
    const int highest_plus_one = first + per_item;
    without += size_t(highest_plus_one);
    if (mesh_point_remap_build(corners.data(), corners.size(), highest_plus_one, remap, to_compact)) {
      with += remap.compact_size();
    }
    else {
      with += size_t(highest_plus_one);
    }
  }
  CHECK(with == size_t(items) * size_t(per_item));
  CHECK(without > with * 20);
}

int main()
{
  test_identity_when_everything_is_used();
  test_thresholds();
  test_render_item_of_a_large_shape();
  test_scattered_and_shared_vertices();
  test_a_deforming_mesh_gathers_with_the_same_remap();
  test_invalid_input_leaves_the_identity();
  test_scene_scale_saving();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_mesh_compact: all tests passed\n");
  return 0;
}
