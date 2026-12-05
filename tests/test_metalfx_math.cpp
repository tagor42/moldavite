/* SPDX-FileCopyrightText: 2026 Blender Foundation / Moldavite
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone pure-C++ unit tests for denoiser_metalfx_math.h helpers.
 * Compile against the patched Cycles tree and its build (C = the Cycles source, B = its build dir):
 *   clang++ -std=c++20 -O2 '-DCCL_NAMESPACE_BEGIN=namespace ccl {' '-DCCL_NAMESPACE_END=}' -DNDEBUG \
 *     -DWITH_SSE2NEON -I$C/src -I$C/lib/macos_arm64/sse2neon tests/test_metalfx_math.cpp \
 *     $B/lib/libcycles_util.a -o /tmp/test_metalfx_math && /tmp/test_metalfx_math
 */

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "util/boundbox.h"
#include "integrator/denoiser_metalfx_math.h"

using namespace ccl;

namespace {

static bool near_f(float a, float b, float eps = 1e-4f)
{
  return std::fabs(a - b) <= eps;
}

static KernelCamera make_perspective_cam(float3 pos,
                                         float yaw_rad,
                                         float fov_rad,
                                         float near_clip,
                                         float far_clip,
                                         int width = 960,
                                         int height = 540,
                                         float shift_x = 0.0f,
                                         float shift_y = 0.0f)
{
  KernelCamera cam = {};
  cam.type = CAMERA_PERSPECTIVE;
  cam.nearclip = near_clip;
  cam.cliplength = far_clip - near_clip;
  cam.width = float(width);
  cam.height = float(height);

  const float cy = std::cos(yaw_rad);
  const float sy = std::sin(yaw_rad);
  /* +Z forward in Cycles camera space, rotated around +Y by yaw_rad. */
  Transform c2w = transform_identity();
  c2w.x = make_float4(cy, 0.0f, sy, pos.x);
  c2w.y = make_float4(0.0f, 1.0f, 0.0f, pos.y);
  c2w.z = make_float4(-sy, 0.0f, cy, pos.z);
  const Transform w2c = transform_inverse(c2w);

  const float aspect = float(width) / float(height);
  BoundBox2D viewplane(make_float2(aspect, 1.0f));
  viewplane.left += shift_x;
  viewplane.right += shift_x;
  viewplane.bottom += shift_y;
  viewplane.top += shift_y;
  const Transform ndctoraster = transform_scale(float(width), float(height), 1.0f);
  const Transform screentondc = transform_from_viewplane(viewplane);
  const Transform screentoraster = ndctoraster * screentondc;
  const Transform rastertoscreen = transform_inverse(screentoraster);

  const ProjectionTransform cameratoscreen = projection_perspective(fov_rad, near_clip, far_clip);
  const ProjectionTransform screentocamera = projection_inverse(cameratoscreen);

  cam.cameratoworld = c2w;
  cam.worldtocamera = w2c;
  cam.motion_pass_pre = w2c;
  cam.motion_pass_post = w2c;
  cam.rastertocamera = screentocamera * rastertoscreen;
  cam.ndctoworld = projection_inverse(screentondc * cameratoscreen * ProjectionTransform(w2c));
  cam.worldtoscreen = cameratoscreen * w2c;
  cam.worldtondc = screentondc * cam.worldtoscreen;
  cam.worldtoraster = ndctoraster * cam.worldtondc;
  cam.perspective_pre = cam.worldtoraster;
  cam.perspective_post = cam.worldtoraster;
  return cam;
}

static KernelCamera make_ortho_cam(float3 pos,
                                   float near_clip,
                                   float far_clip,
                                   int width = 960,
                                   int height = 540,
                                   float ortho_scale = 1.0f,
                                   float shift_x = 0.0f,
                                   float shift_y = 0.0f)
{
  KernelCamera cam = {};
  cam.type = CAMERA_ORTHOGRAPHIC;
  cam.nearclip = near_clip;
  cam.cliplength = far_clip - near_clip;
  cam.width = float(width);
  cam.height = float(height);

  Transform c2w = transform_identity();
  c2w.x.w = pos.x;
  c2w.y.w = pos.y;
  c2w.z.w = pos.z;
  const Transform w2c = transform_inverse(c2w);

  const float aspect = float(width) / float(height);
  BoundBox2D viewplane(make_float2(aspect * ortho_scale, ortho_scale));
  viewplane.left += shift_x;
  viewplane.right += shift_x;
  viewplane.bottom += shift_y;
  viewplane.top += shift_y;
  const Transform ndctoraster = transform_scale(float(width), float(height), 1.0f);
  const Transform screentondc = transform_from_viewplane(viewplane);
  const Transform screentoraster = ndctoraster * screentondc;
  const Transform rastertoscreen = transform_inverse(screentoraster);

  const ProjectionTransform cameratoscreen = projection_orthographic(near_clip, far_clip);
  const ProjectionTransform screentocamera = projection_inverse(cameratoscreen);

  cam.cameratoworld = c2w;
  cam.worldtocamera = w2c;
  cam.motion_pass_pre = w2c;
  cam.motion_pass_post = w2c;
  cam.rastertocamera = screentocamera * rastertoscreen;
  cam.ndctoworld = projection_inverse(screentondc * cameratoscreen * ProjectionTransform(w2c));
  cam.worldtoscreen = cameratoscreen * w2c;
  cam.worldtondc = screentondc * cam.worldtoscreen;
  cam.worldtoraster = ndctoraster * cam.worldtondc;
  cam.perspective_pre = cam.worldtoraster;
  cam.perspective_post = cam.worldtoraster;
  return cam;
}

static void test_reset_predicate()
{
  MetalFXResetInputs in;
  in.light_content_mask = 0x3Fu;
  assert(!should_reset_metalfx_history(in));

  /* Non-content light flags (e.g. OBJECT_MANAGER) do not trigger reset. */
  in.light_update_flags = 0x40u;
  assert(!should_reset_metalfx_history(in));

  /* Integrator lighting/bounce change triggers reset (finding 7). */
  in.integrator_lighting_modified = true;
  assert(should_reset_metalfx_history(in));

  MetalFXIntegratorState s0, s1;
  assert(s0 == s1);
  s1.max_bounce = 4;
  assert(s0 != s1);

  /* Remaining radiance-affecting settings (e.g. volume_max_steps, ao_factor, use_light_tree). */
  MetalFXIntegratorState s2;
  s2.volume_max_steps = 512;
  assert(s0 != s2);
  s2 = s0;
  s2.ao_factor = 0.5f;
  assert(s0 != s2);
  s2 = s0;
  s2.transparent_min_bounce = 2;
  assert(s0 != s2);
  s2 = s0;
  s2.use_emission = false;
  assert(s0 != s2);
  s2 = s0;
  s2.motion_blur = true;
  assert(s0 != s2);

  /* Effective path-guiding settings trigger reset when active (Review 4 #9). */
  s2 = s0;
  s2.use_guiding = true;
  assert(s0 != s2);
  MetalFXIntegratorState s3 = s2;
  s3.use_surface_guiding = true;
  s3.surface_guiding_probability = 0.5f;
  assert(s2 != s3);
  MetalFXIntegratorState s4 = s3;
  s4.guiding_roughness_threshold = 0.25f;
  assert(s3 != s4);

  /* Infinite far clip maps to finite far_clip (1e5f) matching denoising_passes.h. */
  float near_c = 0.0f, far_c = 0.0f;
  compute_metalfx_clip_planes(false, 0.1f, FLT_MAX, near_c, far_c);
  assert(near_f(near_c, 0.1f) && near_f(far_c, 100000.1f, 1.0f));
  assert(near_f(compute_metalfx_reversed_z(false, near_c, far_c, far_c), 0.0f));
}

static void test_jitter_scale_and_mapping()
{
  float sx = 0.0f, sy = 0.0f;
  assert(!parse_metalfx_jitter_scale(nullptr, sx, sy));
  assert(near_f(sx, 1.0f) && near_f(sy, 1.0f));

  assert(!parse_metalfx_jitter_scale("", sx, sy));
  assert(near_f(sx, 1.0f) && near_f(sy, 1.0f));

  assert(parse_metalfx_jitter_scale("-1", sx, sy));
  assert(near_f(sx, -1.0f) && near_f(sy, -1.0f));

  assert(parse_metalfx_jitter_scale("1.0,-1.0", sx, sy));
  assert(near_f(sx, 1.0f) && near_f(sy, -1.0f));

  assert(parse_metalfx_jitter_scale("0 0.5", sx, sy));
  assert(near_f(sx, 0.0f) && near_f(sy, 0.5f));

  assert(!parse_metalfx_jitter_scale("bogus", sx, sy));
  assert(near_f(sx, 1.0f) && near_f(sy, 1.0f));

  const float2 j = make_float2(0.25f, -0.35f);
  const float2 def = compute_metalfx_jitter(j);
  assert(near_f(def.x, 0.25f) && near_f(def.y, 0.35f));

  const float2 flipped = compute_metalfx_jitter(j, -1.0f, 1.0f);
  assert(near_f(flipped.x, -0.25f) && near_f(flipped.y, 0.35f));

  const float2 invalid = compute_metalfx_jitter(make_float2(FLT_MAX, FLT_MAX), -1.0f, -1.0f);
  assert(near_f(invalid.x, 0.0f) && near_f(invalid.y, 0.0f));
}

static void test_pixel_center_nearest()
{
  /* 2x upscale from 4 -> 8: each source pixel covers exactly 2 destination pixels symmetrically. */
  const int expected_2x[8] = {0, 0, 1, 1, 2, 2, 3, 3};
  for (int x = 0; x < 8; ++x) {
    assert(metalfx_nearest_index(x, 4, 8) == expected_2x[x]);
  }
  /* 1.5x upscale from 2 -> 3: centers 1/6, 3/6, 5/6 -> src*center = 1/3, 1.0, 5/3 -> 0, 1, 1. */
  assert(metalfx_nearest_index(0, 2, 3) == 0);
  assert(metalfx_nearest_index(1, 2, 3) == 1);
  assert(metalfx_nearest_index(2, 2, 3) == 1);
  /* 1:1 identity. */
  for (int x = 0; x < 16; ++x) {
    assert(metalfx_nearest_index(x, 16, 16) == x);
  }
}

static void test_camera_cut_detection()
{
  /* Far-clip change triggers cut (finding 8). */
  const KernelCamera c0 = make_perspective_cam(make_float3(0, 0, -5), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const KernelCamera c1 = make_perspective_cam(make_float3(0, 0, -5), 0.0f, M_PI_4_F, 0.1f, 500.0f);
  assert(detect_metalfx_camera_cut(c0, c1));

  /* Small-scale scene (near=0.001, far=20): 5-unit teleport IS caught without 10.0 floor. */
  const KernelCamera small0 = make_perspective_cam(
      make_float3(0, 0, -2), 0.0f, M_PI_4_F, 0.001f, 20.0f);
  const KernelCamera small1 = make_perspective_cam(
      make_float3(5, 0, -2), 0.0f, M_PI_4_F, 0.001f, 20.0f);
  assert(detect_metalfx_camera_cut(small0, small1));

  /* Smooth 12-degree orbit around origin at R=300 (Maya cm scale) is NOT a cut. */
  const float r = 300.0f;
  const float ang = 12.0f * M_PI_F / 180.0f;
  const KernelCamera orb0 = make_perspective_cam(
      make_float3(0, 0, -r), 0.0f, M_PI_4_F, 0.1f, 10000.0f);
  const KernelCamera orb1 = make_perspective_cam(
      make_float3(r * std::sin(ang), 0, -r * std::cos(ang)), -ang, M_PI_4_F, 0.1f, 10000.0f);
  assert(!detect_metalfx_camera_cut(orb0, orb1));
}

static void test_reprojection_jitter_behind_and_ortho_sky()
{
  /* Traced raster position matches Cycles kernel/camera/camera.h: (x, y) - pixel_jitter,
   * with no +0.5 offset (Review 5 #3). */
  const float2 tr_jit = compute_metalfx_traced_raster(480, 270, make_float2(0.25f, -0.35f));
  assert(near_f(tr_jit.x, 479.75f) && near_f(tr_jit.y, 270.35f));
  const float2 tr_invalid = compute_metalfx_traced_raster(
      480, 270, make_float2(FLT_MAX, FLT_MAX));
  assert(near_f(tr_invalid.x, 480.0f) && near_f(tr_invalid.y, 270.0f));

  /* Jittered reprojection: static camera yields exact zero motion regardless of jitter,
   * and metalfx_camera_projection_changed reports false for an unchanged camera. */
  const KernelCamera cam = make_perspective_cam(make_float3(0, 0, -5), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  assert(!camera_has_motion_samples(cam));
  assert(!metalfx_camera_projection_changed(cam, cam));
  const float2 m_static = reproject_metalfx_camera_motion(
      cam, cam, 480.0f, 270.0f, 5.0f, false, 0.3f, -0.2f);
  assert(m_static.x == 0.0f && m_static.y == 0.0f);

  /* Moving camera: traced ray at (x, y) - jitter reconstructs the exact Cycles world hit and
   * matches ground-truth perspective projection during an orbit + dolly (Review 5 #3). */
  const float orbit_ang = 8.0f * M_PI_F / 180.0f;
  const KernelCamera prev_orb = make_perspective_cam(
      make_float3(0.0f, 0.0f, -5.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const KernelCamera curr_orb = make_perspective_cam(
      make_float3(5.0f * std::sin(orbit_ang), 0.1f, -4.6f * std::cos(orbit_ang)),
      -orbit_ang,
      M_PI_4_F,
      0.1f,
      100.0f);
  const int px = 120;
  const int py = 90;
  const float jx = 0.35f;
  const float jy = -0.25f;
  const float z_hit = 3.2f;
  const float2 traced = compute_metalfx_traced_raster(px, py, make_float2(jx, jy));
  const float3 ray_cam = transform_perspective(
      &curr_orb.rastertocamera, make_float3(traced.x, traced.y, 0.0f));
  const float3 p_curr_world = transform_point(
      &curr_orb.cameratoworld, ray_cam * (z_hit / ray_cam.z));
  const float3 gt_prev_r = transform_perspective(&prev_orb.worldtoraster, p_curr_world);
  const float3 gt_curr_r = transform_perspective(&curr_orb.worldtoraster, p_curr_world);
  const float2 gt_motion = make_float2(gt_prev_r.x - gt_curr_r.x, gt_prev_r.y - gt_curr_r.y);

  const float2 m_traced = reproject_metalfx_camera_motion(
      curr_orb, prev_orb, float(px), float(py), z_hit, false, jx, jy);
  assert(near_f(m_traced.x, gt_motion.x, 1e-3f) && near_f(m_traced.y, gt_motion.y, 1e-3f));

  /* Verify a half-pixel offset (the old stage-4 +0.5 bug) produces a measurably different result
   * under perspective dolly+orbit. */
  const float2 m_half_off = reproject_metalfx_camera_motion(
      curr_orb, prev_orb, float(px) + 0.5f, float(py) + 0.5f, z_hit, false, jx, jy);
  assert(std::fabs(m_half_off.x - gt_motion.x) > 0.01f ||
         std::fabs(m_half_off.y - gt_motion.y) > 0.01f);

  /* Behind-prev-camera rejection: point at z=1 in front of curr (z=+2) is at z=-1 behind prev (z=+4). */
  const KernelCamera prev_ahead = make_perspective_cam(
      make_float3(0, 0, 4.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const KernelCamera curr_behind = make_perspective_cam(
      make_float3(0, 0, 2.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const float2 m_behind = reproject_metalfx_camera_motion(
      curr_behind, prev_ahead, 480.0f, 270.0f, 1.0f, false);
  assert(near_f(m_behind.x, 0.0f) && near_f(m_behind.y, 0.0f));

  /* Perspective background sky rotation reprojects ray direction accurately (dividing by w). */
  const float3 d_world = transform_direction(&curr_orb.cameratoworld, ray_cam);
  const float prev_dw = prev_orb.worldtoraster.w.x * d_world.x +
                        prev_orb.worldtoraster.w.y * d_world.y +
                        prev_orb.worldtoraster.w.z * d_world.z;
  const float curr_dw = curr_orb.worldtoraster.w.x * d_world.x +
                        curr_orb.worldtoraster.w.y * d_world.y +
                        curr_orb.worldtoraster.w.z * d_world.z;
  const float3 sky_prev = transform_perspective_direction(&prev_orb.worldtoraster, d_world) /
                          prev_dw;
  const float3 sky_curr = transform_perspective_direction(&curr_orb.worldtoraster, d_world) /
                          curr_dw;
  const float2 m_sky = reproject_metalfx_camera_motion(
      curr_orb, prev_orb, float(px), float(py), 100.0f, true, jx, jy);
  assert(near_f(m_sky.x, sky_prev.x - sky_curr.x, 1e-3f) &&
         near_f(m_sky.y, sky_prev.y - sky_curr.y, 1e-3f));

  /* Ortho sky returns zero motion (finding 8). */
  const KernelCamera o0 = make_ortho_cam(make_float3(0, 0, -5), -50.0f, 50.0f);
  const KernelCamera o1 = make_ortho_cam(make_float3(1.0f, 0, -5), -50.0f, 50.0f);
  const float2 m_ortho_sky = reproject_metalfx_camera_motion(o1, o0, 480.0f, 270.0f, 50.0f, true);
  assert(near_f(m_ortho_sky.x, 0.0f) && near_f(m_ortho_sky.y, 0.0f));

  /* Ortho foreground surface still reprojects cleanly. */
  const float2 m_ortho_fg = reproject_metalfx_camera_motion(o1, o0, 480.0f, 270.0f, 5.0f, false);
  assert(m_ortho_fg.x > 0.0f);
}

static void test_reprojection_moving_object_includes_camera_motion()
{
  /* Review 5 #4: moving object + orbiting camera with no camera motion samples.
   * Cycles computes obj_motion using curr_cam for both endpoints; reprojection must reconstruct
   * P_prev and project it through prev_cam so camera motion is included. */
  const float ang = 6.0f * M_PI_F / 180.0f;
  const KernelCamera prev_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -6.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const KernelCamera curr_cam = make_perspective_cam(
      make_float3(6.0f * std::sin(ang), 0.25f, -6.0f * std::cos(ang)),
      -ang,
      M_PI_4_F,
      0.1f,
      100.0f);

  const int px = 520;
  const int py = 310;
  const float jx = -0.2f;
  const float jy = 0.4f;
  const float z_curr = 3.0f;
  const float2 traced = compute_metalfx_traced_raster(px, py, make_float2(jx, jy));
  const float3 ray_cam = transform_perspective(
      &curr_cam.rastertocamera, make_float3(traced.x, traced.y, 0.0f));
  const float3 p_curr_world = transform_point(
      &curr_cam.cameratoworld, ray_cam * (z_curr / ray_cam.z));

  /* Object moved in X, Y, and Z between previous and current frame. */
  const float3 p_prev_world = p_curr_world + make_float3(-0.35f, 0.22f, 0.45f);

  /* Cycles' object-only backward motion when curr_cam has no motion samples: */
  const float3 r_curr_in_curr = transform_perspective(&curr_cam.worldtoraster, p_curr_world);
  const float3 r_prev_in_curr = transform_perspective(&curr_cam.worldtoraster, p_prev_world);
  const float z_curr_in_curr = transform_point(&curr_cam.worldtocamera, p_curr_world).z;
  const float z_prev_in_curr = transform_point(&curr_cam.worldtocamera, p_prev_world).z;
  const float3 obj_motion = make_float3(r_prev_in_curr.x - r_curr_in_curr.x,
                                        r_prev_in_curr.y - r_curr_in_curr.y,
                                        z_prev_in_curr - z_curr_in_curr);

  /* Ground truth: project P_prev through prev_cam, P_curr through curr_cam. */
  const float3 r_prev_in_prev = transform_perspective(&prev_cam.worldtoraster, p_prev_world);
  const float2 gt_combined = make_float2(r_prev_in_prev.x - r_curr_in_curr.x,
                                         r_prev_in_prev.y - r_curr_in_curr.y);

  const float2 m_combined = reproject_metalfx_camera_motion(
      curr_cam, prev_cam, float(px), float(py), z_curr, false, jx, jy, obj_motion);
  assert(near_f(m_combined.x, gt_combined.x, 1e-3f));
  assert(near_f(m_combined.y, gt_combined.y, 1e-3f));
  /* Must include camera motion (not just object-only motion). */
  assert(std::fabs(m_combined.x - obj_motion.x) > 10.0f);

  /* Static camera + moving object returns exact object-only motion. */
  const float2 m_same_cam = reproject_metalfx_camera_motion(
      curr_cam, curr_cam, float(px), float(py), z_curr, false, jx, jy, obj_motion);
  assert(m_same_cam.x == obj_motion.x && m_same_cam.y == obj_motion.y);

  /* Moving object whose previous world position is behind prev_cam is rejected to (0, 0). */
  const float3 p_prev_behind = make_float3(0.0f, 0.0f, -8.0f);
  const float3 r_beh_in_curr = transform_perspective(&curr_cam.worldtoraster, p_prev_behind);
  const float z_beh_in_curr = transform_point(&curr_cam.worldtocamera, p_prev_behind).z;
  const float3 obj_motion_beh = make_float3(r_beh_in_curr.x - r_curr_in_curr.x,
                                            r_beh_in_curr.y - r_curr_in_curr.y,
                                            z_beh_in_curr - z_curr_in_curr);
  const float2 m_beh = reproject_metalfx_camera_motion(
      curr_cam, prev_cam, float(px), float(py), z_curr, false, jx, jy, obj_motion_beh);
  assert(near_f(m_beh.x, 0.0f) && near_f(m_beh.y, 0.0f));

  /* Orthographic moving camera + moving object includes both motions. */
  const KernelCamera o_prev = make_ortho_cam(make_float3(0.0f, 0.0f, -5.0f), -50.0f, 50.0f);
  const KernelCamera o_curr = make_ortho_cam(make_float3(0.4f, -0.2f, -5.0f), -50.0f, 50.0f);
  const float3 o_ray = transform_perspective(
      &o_curr.rastertocamera, make_float3(traced.x, traced.y, 0.0f));
  const float3 o_p_curr = transform_point(&o_curr.cameratoworld, make_float3(o_ray.x, o_ray.y, 4.0f));
  const float3 o_p_prev = o_p_curr + make_float3(0.25f, -0.15f, 1.2f);
  const float3 o_r_curr = transform_perspective(&o_curr.worldtoraster, o_p_curr);
  const float3 o_r_prev_in_curr = transform_perspective(&o_curr.worldtoraster, o_p_prev);
  const float3 o_obj_motion = make_float3(
      o_r_prev_in_curr.x - o_r_curr.x,
      o_r_prev_in_curr.y - o_r_curr.y,
      transform_point(&o_curr.worldtocamera, o_p_prev).z -
          transform_point(&o_curr.worldtocamera, o_p_curr).z);
  const float3 o_gt_prev = transform_perspective(&o_prev.worldtoraster, o_p_prev);
  const float2 o_m = reproject_metalfx_camera_motion(
      o_curr, o_prev, float(px), float(py), 4.0f, false, jx, jy, o_obj_motion);
  assert(near_f(o_m.x, o_gt_prev.x - o_r_curr.x, 1e-3f));
  assert(near_f(o_m.y, o_gt_prev.y - o_r_curr.y, 1e-3f));
}

static void test_sampled_motion_behind_camera_validation()
{
  /* Review 5 #5: with --motion-pass, reject perspective foreground endpoints behind the sampled
   * previous camera (z_cam + dz <= 0) in the MetalFX guide path only. */
  const float2 valid_fg = validate_metalfx_sampled_motion(
      false, false, 3.0f, make_float3(12.5f, -4.0f, -1.0f));
  assert(near_f(valid_fg.x, 12.5f) && near_f(valid_fg.y, -4.0f));

  const float2 behind_fg = validate_metalfx_sampled_motion(
      false, false, 2.0f, make_float3(85.0f, -40.0f, -3.5f));
  assert(behind_fg.x == 0.0f && behind_fg.y == 0.0f);

  const float2 on_plane_fg = validate_metalfx_sampled_motion(
      false, false, 2.0f, make_float3(85.0f, -40.0f, -2.0f));
  assert(on_plane_fg.x == 0.0f && on_plane_fg.y == 0.0f);

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float2 nan_dz_fg = validate_metalfx_sampled_motion(
      false, false, 2.0f, make_float3(5.0f, 3.0f, nan_v));
  assert(nan_dz_fg.x == 0.0f && nan_dz_fg.y == 0.0f);

  /* Perspective background is unaffected by foreground dz check. */
  const float2 persp_bg = validate_metalfx_sampled_motion(
      false, true, 1000.0f, make_float3(-7.0f, 2.0f, 0.0f));
  assert(near_f(persp_bg.x, -7.0f) && near_f(persp_bg.y, 2.0f));

  /* Orthographic foreground allows negative camera-space Z; ortho background stays zero. */
  const float2 ortho_fg = validate_metalfx_sampled_motion(
      true, false, -2.0f, make_float3(4.0f, -1.0f, -5.0f));
  assert(near_f(ortho_fg.x, 4.0f) && near_f(ortho_fg.y, -1.0f));

  const float2 ortho_bg = validate_metalfx_sampled_motion(
      true, true, 50.0f, make_float3(4.0f, -1.0f, 0.0f));
  assert(ortho_bg.x == 0.0f && ortho_bg.y == 0.0f);
}

static void apply_sampled_motion_pre_with_curr_lens(KernelCamera &curr,
                                                    const KernelCamera &prev_pose)
{
  /* Mirrors Cycles Camera::update() with --motion-pass when fov_pre == fov and
   * viewplane_pre == viewplane: perspective_pre uses curr's lens with prev_pose's transform. */
  const ProjectionTransform curr_cam_to_raster = curr.worldtoraster * curr.cameratoworld;
  curr.motion_pass_pre = prev_pose.worldtocamera;
  curr.perspective_pre = curr_cam_to_raster * prev_pose.worldtocamera;
}

static void test_perspective_sky_both_paths()
{
  /* Review 6 #3: perspective sky motion must divide by w and check prev_w in both MetalFX guide
   * paths (sampled motion pass and camera reprojection fallback). */
  const float yaw = 14.0f * M_PI_F / 180.0f;
  const KernelCamera prev_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -5.0f), 0.0f, 60.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  const KernelCamera curr_reproj = make_perspective_cam(
      make_float3(5.0f * std::sin(yaw), 0.2f, -5.0f * std::cos(yaw)),
      -yaw,
      60.0f * M_PI_F / 180.0f,
      0.1f,
      100.0f);
  KernelCamera curr_sampled = curr_reproj;
  apply_sampled_motion_pre_with_curr_lens(curr_sampled, prev_cam);

  const int test_pixels[][2] = {{40, 30}, {480, 270}, {910, 500}, {80, 490}};
  const float jx = 0.25f;
  const float jy = -0.3f;
  for (const auto &pt : test_pixels) {
    const float2 traced = compute_metalfx_traced_raster(pt[0], pt[1], make_float2(jx, jy));
    const float3 p_cam = transform_perspective(
        &curr_sampled.rastertocamera, make_float3(traced.x, traced.y, 0.0f));
    const float3 d_world = normalize(transform_direction(&curr_sampled.cameratoworld, p_cam));

    const float3 sampled_pass = compute_metalfx_sampled_sky_motion(curr_sampled, d_world);
    assert(sampled_pass.z == 0.0f);
    const float2 m_sampled = validate_metalfx_sampled_motion(
        false, true, 100.0f, sampled_pass, traced);
    const float2 m_reproj = reproject_metalfx_camera_motion(
        curr_reproj, prev_cam, float(pt[0]), float(pt[1]), 100.0f, true, jx, jy);

    assert(near_f(m_sampled.x, m_reproj.x, 1e-3f));
    assert(near_f(m_sampled.y, m_reproj.y, 1e-3f));

    /* Verify dividing by w changes the result at off-center pixels (unlike raw
     * camera_motion_vector_direction without /w). */
    if (pt[0] == 40) {
      const float3 raw_prev = transform_perspective_direction(
          &curr_sampled.perspective_pre, d_world);
      const float3 raw_curr = transform_perspective_direction(
          &curr_sampled.worldtoraster, d_world);
      assert(std::fabs((raw_prev.x - raw_curr.x) - m_sampled.x) > 5.0f);
    }
  }

  /* Sky direction behind prev_cam (prev_w <= 0) is rejected to (0, 0) in BOTH paths. */
  const float big_yaw = 100.0f * M_PI_F / 180.0f;
  const KernelCamera curr_turned = make_perspective_cam(
      make_float3(0.0f, 0.0f, -5.0f), big_yaw, 60.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  KernelCamera curr_turned_sampled = curr_turned;
  apply_sampled_motion_pre_with_curr_lens(curr_turned_sampled, prev_cam);

  const float2 corner_traced = compute_metalfx_traced_raster(920, 270);
  const float3 corner_cam = transform_perspective(
      &curr_turned.rastertocamera, make_float3(corner_traced.x, corner_traced.y, 0.0f));
  const float3 corner_dir = normalize(transform_direction(&curr_turned.cameratoworld, corner_cam));
  const float prev_w = prev_cam.worldtoraster.w.x * corner_dir.x +
                       prev_cam.worldtoraster.w.y * corner_dir.y +
                       prev_cam.worldtoraster.w.z * corner_dir.z;
  assert(prev_w <= 0.0f);

  const float3 bad_sky_pass = compute_metalfx_sampled_sky_motion(curr_turned_sampled, corner_dir);
  assert(bad_sky_pass.z < 0.0f);
  const float2 bad_sampled = validate_metalfx_sampled_motion(
      false, true, 100.0f, bad_sky_pass, corner_traced);
  const float2 bad_reproj = reproject_metalfx_camera_motion(
      curr_turned, prev_cam, 920.0f, 270.0f, 100.0f, true);
  assert(bad_sampled.x == 0.0f && bad_sampled.y == 0.0f);
  assert(bad_reproj.x == 0.0f && bad_reproj.y == 0.0f);
}

static void test_half_float_range_and_nonfinite_rejection()
{
  /* Review 6 #5: reject vectors outside the binary16 range [-65504, 65504] before half2
   * conversion, and reject the whole vector when either XY component is non-finite. */
  const float2 at_limit = validate_metalfx_sampled_motion(
      false, false, 5.0f, make_float3(kMetalFXMaxHalfMotion, -kMetalFXMaxHalfMotion, 0.0f));
  assert(near_f(at_limit.x, kMetalFXMaxHalfMotion) && near_f(at_limit.y, -kMetalFXMaxHalfMotion));

  const float2 over_x = validate_metalfx_sampled_motion(
      false, false, 5.0f, make_float3(65505.0f, 4.0f, 0.0f));
  assert(over_x.x == 0.0f && over_x.y == 0.0f);

  const float2 over_y = validate_metalfx_sampled_motion(
      false, false, 5.0f, make_float3(-3.0f, -70000.0f, 0.0f));
  assert(over_y.x == 0.0f && over_y.y == 0.0f);

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float inf_v = std::numeric_limits<float>::infinity();
  const float2 nan_x = validate_metalfx_sampled_motion(
      false, false, 5.0f, make_float3(nan_v, 12.0f, 0.0f));
  assert(nan_x.x == 0.0f && nan_x.y == 0.0f);

  const float2 nan_y = validate_metalfx_sampled_motion(
      false, false, 5.0f, make_float3(12.0f, nan_v, 0.0f));
  assert(nan_y.x == 0.0f && nan_y.y == 0.0f);

  const float2 inf_x = validate_metalfx_sampled_motion(
      true, false, 5.0f, make_float3(inf_v, -7.0f, 0.0f));
  assert(inf_x.x == 0.0f && inf_x.y == 0.0f);

  const float2 neg_inf_y = validate_metalfx_sampled_motion(
      false, true, 100.0f, make_float3(8.0f, -inf_v, 0.0f));
  assert(neg_inf_y.x == 0.0f && neg_inf_y.y == 0.0f);

  /* Overflow introduced by lens_remap must also be rejected before half2 conversion. */
  MetalFXLensRemap big_remap;
  big_remap.active = true;
  big_remap.scale = make_float2(1.5f, 1.5f);
  big_remap.offset = make_float2(0.0f, 0.0f);
  const float2 remap_overflow = validate_metalfx_sampled_motion(
      false, false, 5.0f, make_float3(50000.0f, 0.0f, 0.0f), make_float2(480.0f, 270.0f), big_remap);
  assert(remap_overflow.x == 0.0f && remap_overflow.y == 0.0f);

  /* Reprojection path: point barely in front of prev_cam (prev_w = 1e-4) explodes past 65504 px
   * and must be rejected as a whole vector to (0, 0). */
  const KernelCamera prev_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, 0.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const KernelCamera curr_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -2.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  /* Off-center pixel at z_cam = 2.0001 sits at world z = 0.0001 -> prev_w = 1e-4 -> huge x/w. */
  const float2 reproj_huge = reproject_metalfx_camera_motion(
      curr_cam, prev_cam, 100.0f, 100.0f, 2.0001f, false);
  assert(reproj_huge.x == 0.0f && reproj_huge.y == 0.0f);

  /* Reprojection path with one non-finite object motion component rejects whole vector. */
  const float2 reproj_nan = reproject_metalfx_camera_motion(
      curr_cam, prev_cam, 480.0f, 270.0f, 5.0f, false, 0.0f, 0.0f, make_float3(nan_v, 3.0f, 0.0f));
  assert(reproj_nan.x == 0.0f && reproj_nan.y == 0.0f);
}

static void test_sampled_zoom_and_lens_shift_remap()
{
  /* Review 6 #2: sampled camera dolly + zoom (fov 50 -> 40 deg) where perspective_pre uses curr's
   * lens and motion_pass_pre == prev_cam.worldtocamera. Remapping must recover the zoom component
   * for static foreground, moving foreground, and perspective sky. */
  const float yaw = 5.0f * M_PI_F / 180.0f;
  const KernelCamera prev_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -6.0f), 0.0f, 50.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  KernelCamera curr_cam = make_perspective_cam(
      make_float3(0.3f, 0.1f, -5.5f), -yaw, 40.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  apply_sampled_motion_pre_with_curr_lens(curr_cam, prev_cam);

  const MetalFXLensRemap remap = compute_metalfx_sampled_lens_remap(prev_cam, curr_cam);
  assert(remap.active);

  const int px = 140;
  const int py = 430;
  const float jx = 0.2f;
  const float jy = -0.15f;
  const float2 traced = compute_metalfx_traced_raster(px, py, make_float2(jx, jy));
  const float3 ray_cam = transform_perspective(
      &curr_cam.rastertocamera, make_float3(traced.x, traced.y, 0.0f));
  const float z_curr = 4.0f;
  const float3 p_curr = transform_point(&curr_cam.cameratoworld, ray_cam * (z_curr / ray_cam.z));

  /* 1. Static foreground point under dolly + zoom. */
  const float3 r_curr = transform_perspective(&curr_cam.worldtoraster, p_curr);
  const float3 r_pre_sampled = transform_perspective(&curr_cam.perspective_pre, p_curr);
  const float z_pre = transform_point(&curr_cam.motion_pass_pre, p_curr).z;
  const float3 sampled_static = make_float3(
      r_pre_sampled.x - r_curr.x, r_pre_sampled.y - r_curr.y, z_pre - z_curr);

  const float3 r_pre_true = transform_perspective(&prev_cam.worldtoraster, p_curr);
  const float2 gt_static = make_float2(r_pre_true.x - r_curr.x, r_pre_true.y - r_curr.y);

  const float2 remapped_static = validate_metalfx_sampled_motion(
      false, false, z_curr, sampled_static, traced, remap);
  assert(near_f(remapped_static.x, gt_static.x, 1e-3f));
  assert(near_f(remapped_static.y, gt_static.y, 1e-3f));
  /* Un-remapped sampled motion misses the zoom component by > 10 px at this corner. */
  assert(std::fabs(sampled_static.x - gt_static.x) > 10.0f);

  /* 2. Moving foreground object during dolly + zoom. */
  const float3 p_prev_obj = p_curr + make_float3(0.18f, -0.24f, 0.3f);
  const float3 r_obj_sampled = transform_perspective(&curr_cam.perspective_pre, p_prev_obj);
  const float z_obj_pre = transform_point(&curr_cam.motion_pass_pre, p_prev_obj).z;
  const float3 sampled_moving = make_float3(
      r_obj_sampled.x - r_curr.x, r_obj_sampled.y - r_curr.y, z_obj_pre - z_curr);
  const float3 r_obj_true = transform_perspective(&prev_cam.worldtoraster, p_prev_obj);
  const float2 gt_moving = make_float2(r_obj_true.x - r_curr.x, r_obj_true.y - r_curr.y);

  const float2 remapped_moving = validate_metalfx_sampled_motion(
      false, false, z_curr, sampled_moving, traced, remap);
  assert(near_f(remapped_moving.x, gt_moving.x, 1e-3f));
  assert(near_f(remapped_moving.y, gt_moving.y, 1e-3f));

  /* 3. Perspective sky during dolly + zoom. */
  const float3 d_world = normalize(transform_direction(&curr_cam.cameratoworld, ray_cam));
  const float3 sky_sampled = compute_metalfx_sampled_sky_motion(curr_cam, d_world);
  const float3 sky_gt = compute_metalfx_perspective_sky_pass(
      curr_cam.worldtoraster, prev_cam.worldtoraster, d_world);
  const float2 remapped_sky = validate_metalfx_sampled_motion(
      false, true, 100.0f, sky_sampled, traced, remap);
  assert(near_f(remapped_sky.x, sky_gt.x, 1e-3f));
  assert(near_f(remapped_sky.y, sky_gt.y, 1e-3f));

  /* 4. Perspective dolly + lens shift. */
  const KernelCamera prev_shift = make_perspective_cam(
      make_float3(0.0f, 0.0f, -6.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f, 960, 540, 0.0f, 0.0f);
  KernelCamera curr_shift = make_perspective_cam(
      make_float3(0.2f, 0.0f, -5.8f), 0.0f, M_PI_4_F, 0.1f, 100.0f, 960, 540, 0.15f, -0.1f);
  apply_sampled_motion_pre_with_curr_lens(curr_shift, prev_shift);
  const MetalFXLensRemap shift_remap = compute_metalfx_sampled_lens_remap(prev_shift, curr_shift);
  assert(shift_remap.active);
  const float3 r_shift_curr = transform_perspective(&curr_shift.worldtoraster, p_curr);
  const float3 r_shift_samp = transform_perspective(&curr_shift.perspective_pre, p_curr);
  const float3 r_shift_true = transform_perspective(&prev_shift.worldtoraster, p_curr);
  const float z_shift_curr = transform_point(&curr_shift.worldtocamera, p_curr).z;
  const float z_shift_pre = transform_point(&curr_shift.motion_pass_pre, p_curr).z;
  const float2 remapped_shift = validate_metalfx_sampled_motion(
      false,
      false,
      z_shift_curr,
      make_float3(
          r_shift_samp.x - r_shift_curr.x, r_shift_samp.y - r_shift_curr.y, z_shift_pre - z_shift_curr),
      make_float2(r_shift_curr.x, r_shift_curr.y),
      shift_remap);
  assert(near_f(remapped_shift.x, r_shift_true.x - r_shift_curr.x, 1e-3f));
  assert(near_f(remapped_shift.y, r_shift_true.y - r_shift_curr.y, 1e-3f));

  /* 5. Orthographic dolly + ortho-scale zoom. */
  const KernelCamera o_prev = make_ortho_cam(
      make_float3(0.0f, 0.0f, -5.0f), -50.0f, 50.0f, 960, 540, 1.0f);
  KernelCamera o_curr = make_ortho_cam(
      make_float3(0.25f, -0.1f, -5.0f), -50.0f, 50.0f, 960, 540, 0.8f);
  apply_sampled_motion_pre_with_curr_lens(o_curr, o_prev);
  const MetalFXLensRemap o_remap = compute_metalfx_sampled_lens_remap(o_prev, o_curr);
  assert(o_remap.active);
  const float3 op = make_float3(0.4f, -0.3f, 2.0f);
  const float3 or_curr = transform_perspective(&o_curr.worldtoraster, op);
  const float3 or_samp = transform_perspective(&o_curr.perspective_pre, op);
  const float3 or_true = transform_perspective(&o_prev.worldtoraster, op);
  const float2 remapped_ortho = validate_metalfx_sampled_motion(
      true,
      false,
      7.0f,
      make_float3(or_samp.x - or_curr.x, or_samp.y - or_curr.y, 0.0f),
      make_float2(or_curr.x, or_curr.y),
      o_remap);
  assert(near_f(remapped_ortho.x, or_true.x - or_curr.x, 1e-3f));
  assert(near_f(remapped_ortho.y, or_true.y - or_curr.y, 1e-3f));

  /* 6. Unchanged lens (pure orbit) leaves remap inactive. */
  KernelCamera curr_same_lens = make_perspective_cam(
      make_float3(0.3f, 0.1f, -5.5f), -yaw, 50.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  apply_sampled_motion_pre_with_curr_lens(curr_same_lens, prev_cam);
  assert(!compute_metalfx_sampled_lens_remap(prev_cam, curr_same_lens).active);

  /* 7. Skipped frame (motion_pass_pre != prev_cam.worldtocamera) does not apply prev_cam's lens. */
  const KernelCamera mid_cam = make_perspective_cam(
      make_float3(0.15f, 0.05f, -5.75f), -0.5f * yaw, 45.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  KernelCamera curr_skipped = make_perspective_cam(
      make_float3(0.3f, 0.1f, -5.5f), -yaw, 40.0f * M_PI_F / 180.0f, 0.1f, 100.0f);
  apply_sampled_motion_pre_with_curr_lens(curr_skipped, mid_cam);
  assert(!compute_metalfx_sampled_lens_remap(prev_cam, curr_skipped).active);
}

static void test_dof_pinhole_gate()
{
  /* Review 6 #4: camera reprojection fallback reconstructs hits on the pinhole ray, so it must be
   * gated off when depth of field (aperturesize > 0) or spherical stereo is active. */
  const KernelCamera prev_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -5.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  KernelCamera curr_pinhole = make_perspective_cam(
      make_float3(0.2f, 0.0f, -5.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  assert(metalfx_is_pinhole_camera(curr_pinhole));
  assert(metalfx_should_use_camera_reprojection(
      prev_cam, curr_pinhole, true, true, false, false));

  KernelCamera curr_dof = curr_pinhole;
  curr_dof.aperturesize = 0.05f;
  assert(!metalfx_is_pinhole_camera(curr_dof));
  assert(!metalfx_should_use_camera_reprojection(
      prev_cam, curr_dof, true, true, false, false));

  KernelCamera curr_stereo = curr_pinhole;
  curr_stereo.interocular_offset = 0.065f;
  assert(!metalfx_is_pinhole_camera(curr_stereo));
  assert(!metalfx_should_use_camera_reprojection(
      prev_cam, curr_stereo, true, true, false, false));
}

static void test_deform_aov_delta_and_reprojection()
{
  /* 1. Valid-sample extraction: accept only when AOV was written exactly once per sample. */
  const float3 d1 = metalfx_extract_deform_delta(make_float3(0.2f, -0.4f, 0.6f), 1.0f, 1, 1.0f);
  assert(near_f(d1.x, 0.2f, 1e-6f));
  assert(near_f(d1.y, -0.4f, 1e-6f));
  assert(near_f(d1.z, 0.6f, 1e-6f));

  const float3 d4 = metalfx_extract_deform_delta(make_float3(0.8f, -1.6f, 2.4f), 4.0f, 4, 0.25f);
  assert(near_f(d4.x, 0.2f, 1e-6f));
  assert(near_f(d4.y, -0.4f, 1e-6f));
  assert(near_f(d4.z, 0.6f, 1e-6f));

  /* Background (w=0), partial silhouette (w=3 of 4), and multi-hit transparent (w=2 of 1). */
  const float3 bg = metalfx_extract_deform_delta(make_float3(0.5f, 0.5f, 0.5f), 0.0f, 1, 1.0f);
  assert(bg.x == 0.0f && bg.y == 0.0f && bg.z == 0.0f);
  const float3 partial = metalfx_extract_deform_delta(
      make_float3(0.8f, -1.6f, 2.4f), 3.0f, 4, 0.25f);
  assert(partial.x == 0.0f && partial.y == 0.0f && partial.z == 0.0f);
  const float3 multi = metalfx_extract_deform_delta(
      make_float3(0.4f, -0.8f, 1.2f), 2.0f, 1, 1.0f);
  assert(multi.x == 0.0f && multi.y == 0.0f && multi.z == 0.0f);

  /* Non-finite AOV rejected. */
  const float3 bad = metalfx_extract_deform_delta(
      make_float3(NAN, 0.0f, 0.0f), 1.0f, 1, 1.0f);
  assert(bad.x == 0.0f && bad.y == 0.0f && bad.z == 0.0f);

  /* 2. Stationary camera reprojection gate: enabled only when has_deform_aov is true, still off
   * when camera has motion samples (--motion-pass) or same_frame/should_reset. */
  const KernelCamera cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -5.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  assert(!metalfx_should_use_camera_reprojection(cam, cam, true, true, false, false, false));
  assert(metalfx_should_use_camera_reprojection(cam, cam, true, true, false, false, true));
  assert(!metalfx_should_use_camera_reprojection(cam, cam, true, true, false, true, true));
  assert(!metalfx_should_use_camera_reprojection(cam, cam, true, true, true, false, true));

  /* 3. Perspective orbiting camera + deforming vertex delta matches exact previous projection. */
  const KernelCamera prev_cam = make_perspective_cam(
      make_float3(0.0f, 0.0f, -5.0f), 0.0f, M_PI_4_F, 0.1f, 100.0f);
  const KernelCamera curr_cam = make_perspective_cam(
      make_float3(0.35f, 0.10f, -4.9f), -0.05f, M_PI_4_F, 0.1f, 100.0f);
  const float3 p_curr = make_float3(0.4f, -0.2f, 0.5f);
  const float3 deform_delta = make_float3(-0.18f, 0.12f, -0.07f);
  const float3 p_prev = p_curr + deform_delta;
  const float3 r_curr = transform_perspective(&curr_cam.worldtoraster, p_curr);
  const float3 r_prev = transform_perspective(&prev_cam.worldtoraster, p_prev);
  const float3 p_curr_cam = transform_point(&curr_cam.worldtocamera, p_curr);
  const float2 mv_orbit = reproject_metalfx_camera_motion(curr_cam,
                                                          prev_cam,
                                                          r_curr.x,
                                                          r_curr.y,
                                                          p_curr_cam.z,
                                                          false,
                                                          0.0f,
                                                          0.0f,
                                                          make_float3(0.0f, 0.0f, 0.0f),
                                                          deform_delta);
  assert(near_f(mv_orbit.x, r_prev.x - r_curr.x, 1e-3f));
  assert(near_f(mv_orbit.y, r_prev.y - r_curr.y, 1e-3f));

  /* 4. Stationary perspective camera + deforming vertex delta (pure deformation motion). */
  const float3 r_prev_still = transform_perspective(&curr_cam.worldtoraster, p_prev);
  const float2 mv_still = reproject_metalfx_camera_motion(curr_cam,
                                                          curr_cam,
                                                          r_curr.x,
                                                          r_curr.y,
                                                          p_curr_cam.z,
                                                          false,
                                                          0.0f,
                                                          0.0f,
                                                          make_float3(0.0f, 0.0f, 0.0f),
                                                          deform_delta);
  assert(near_f(mv_still.x, r_prev_still.x - r_curr.x, 1e-3f));
  assert(near_f(mv_still.y, r_prev_still.y - r_curr.y, 1e-3f));

  /* 5. Deformed previous point behind prev_cam is rejected (returns 0, 0). */
  const float2 mv_behind = reproject_metalfx_camera_motion(curr_cam,
                                                           prev_cam,
                                                           r_curr.x,
                                                           r_curr.y,
                                                           p_curr_cam.z,
                                                           false,
                                                           0.0f,
                                                           0.0f,
                                                           make_float3(0.0f, 0.0f, 0.0f),
                                                           make_float3(0.0f, 0.0f, -10.0f));
  assert(mv_behind.x == 0.0f && mv_behind.y == 0.0f);

  /* 6. Orthographic camera + deforming vertex delta. */
  const KernelCamera o_prev = make_ortho_cam(
      make_float3(0.0f, 0.0f, -5.0f), -50.0f, 50.0f, 960, 540, 1.0f);
  const KernelCamera o_curr = make_ortho_cam(
      make_float3(0.2f, -0.1f, -5.0f), -50.0f, 50.0f, 960, 540, 1.0f);
  const float3 or_curr = transform_perspective(&o_curr.worldtoraster, p_curr);
  const float3 or_prev = transform_perspective(&o_prev.worldtoraster, p_prev);
  const float3 op_curr_cam = transform_point(&o_curr.worldtocamera, p_curr);
  const float2 mv_ortho = reproject_metalfx_camera_motion(o_curr,
                                                          o_prev,
                                                          or_curr.x,
                                                          or_curr.y,
                                                          op_curr_cam.z,
                                                          false,
                                                          0.0f,
                                                          0.0f,
                                                          make_float3(0.0f, 0.0f, 0.0f),
                                                          deform_delta);
  assert(near_f(mv_ortho.x, or_prev.x - or_curr.x, 1e-3f));
  assert(near_f(mv_ortho.y, or_prev.y - or_curr.y, 1e-3f));
}

/* The one decision (SessionParams::deform_aov_enabled calls it): the setting turns the deform
 * AOV on only for a viewport session, never for a background (final) one; the env variable is a
 * developer override in any session ("1" on, "0" forced off). Maya never passes it to final
 * frames (cycles_render.sanitize_final_env); the MetalFX bench sets it for the driver on purpose. */
static void test_deform_aov_enabled_decision()
{
  const char *saved = std::getenv("SILICA_METALFX_DEFORM_AOV");
  const std::string saved_value = saved ? saved : "";

  unsetenv("SILICA_METALFX_DEFORM_AOV");
  assert(!metalfx_deform_aov_enabled(false, false));
  assert(metalfx_deform_aov_enabled(false, true));
  assert(!metalfx_deform_aov_enabled(true, false));
  assert(!metalfx_deform_aov_enabled(true, true));  /* final frames ignore the setting */

  setenv("SILICA_METALFX_DEFORM_AOV", "1", 1);
  assert(metalfx_deform_aov_enabled(false, false));  /* developer override on */
  assert(metalfx_deform_aov_enabled(false, true));
  assert(metalfx_deform_aov_enabled(true, false));  /* ...also in the driver (bench_metalfx) */
  assert(metalfx_deform_aov_enabled(true, true));

  setenv("SILICA_METALFX_DEFORM_AOV", "0", 1);
  assert(!metalfx_deform_aov_enabled(false, true));  /* forced off beats the setting */
  assert(!metalfx_deform_aov_enabled(false, false));
  assert(!metalfx_deform_aov_enabled(true, true));

  for (const char *other : {"", "2", "10", "true", "on"}) {
    setenv("SILICA_METALFX_DEFORM_AOV", other, 1);
    assert(metalfx_deform_aov_enabled(false, true));   /* anything else defers to the setting */
    assert(!metalfx_deform_aov_enabled(false, false));
  }

  if (saved) {
    setenv("SILICA_METALFX_DEFORM_AOV", saved_value.c_str(), 1);
  }
  else {
    unsetenv("SILICA_METALFX_DEFORM_AOV");
  }
}

static void test_deform_aov_stale_gate_and_nonzero_scan()
{
  /* 1. Stale-delta gate: must apply silica_dP ONLY on the first encode of a non-reset frame
   * whose uploaded generation is non-zero and advanced past the last completed MetalFX encode. */
  assert(!metalfx_should_use_deform_aov(false, false, false, 1, 0));  /* no silica_dP pass */
  assert(!metalfx_should_use_deform_aov(true, true, false, 1, 0));    /* same_frame refinement */
  assert(!metalfx_should_use_deform_aov(true, false, true, 1, 0));    /* history reset */
  assert(!metalfx_should_use_deform_aov(true, false, false, 0, 0));   /* never synced */
  assert(metalfx_should_use_deform_aov(true, false, false, 1, 0));    /* fresh delta frame 2 */

  /* After playback frame 2 completes (last_denoised_deform_gen = 1), playback stops and the
   * user orbits the camera: uploaded_deform_gen is still 1 -> MUST be suppressed (stale!). */
  assert(!metalfx_should_use_deform_aov(true, false, false, 1, 1));

  /* Playback resumes on frame 3 (fresh non-zero silica_dP bumps gen -> 2): re-enabled. */
  assert(metalfx_should_use_deform_aov(true, false, false, 2, 1));
  /* Second sample of frame 3 (same_frame=true) is suppressed even before gen advances. */
  assert(!metalfx_should_use_deform_aov(true, true, false, 2, 2));

  /* 2. Non-zero finite vec3 array scan used by HdCyclesMesh::PopulatePrimvars. */
  assert(!metalfx_vec3f_array_has_nonzero(nullptr, 4));
  const float zeros[6] = {0.0f, -0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  assert(!metalfx_vec3f_array_has_nonzero(zeros, 0));
  assert(!metalfx_vec3f_array_has_nonzero(zeros, 2));
  const float nonfinite_only[3] = {NAN, INFINITY, -INFINITY};
  assert(!metalfx_vec3f_array_has_nonzero(nonfinite_only, 1));
  const float one_nonzero[6] = {0.0f, 0.0f, 0.0f, 0.0f, -1e-6f, 0.0f};
  assert(metalfx_vec3f_array_has_nonzero(one_nonzero, 2));
}

}  // namespace

int main()
{
  test_reset_predicate();
  test_jitter_scale_and_mapping();
  test_pixel_center_nearest();
  test_camera_cut_detection();
  test_reprojection_jitter_behind_and_ortho_sky();
  test_reprojection_moving_object_includes_camera_motion();
  test_sampled_motion_behind_camera_validation();
  test_perspective_sky_both_paths();
  test_half_float_range_and_nonfinite_rejection();
  test_sampled_zoom_and_lens_shift_remap();
  test_dof_pinhole_gate();
  test_deform_aov_delta_and_reprojection();
  test_deform_aov_enabled_decision();
  test_deform_aov_stale_gate_and_nonzero_scan();
  std::printf("test_metalfx_math: all checks passed\n");
  return 0;
}
