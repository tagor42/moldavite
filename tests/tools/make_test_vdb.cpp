// make_test_vdb.cpp — Deterministic OpenVDB test asset generator for Moldavite VDB tests.
//
// Generates procedural OpenVDB files without requiring pyopenvdb or Bifrost:
//   1. fog_sphere.vdb      — float "density" grid: noisy spherical cloud
//   2. flame.vdb           — float "density" + float "temperature" grids: flame + smoke plume
//   3. colored_fog.vdb     — float "density" + vec3s "Cd" colour grids: RGB-tinted cloud
//   4. anim_fog.0001.vdb,
//      anim_fog.0002.vdb   — 2-frame VDB sequence for frame-token ("####" / "<f>") verification
//   5. velocity_fog.vdb  — density plus vec3 "vel" and scalar "vel.x/.y/.z" grids
//
// Dependencies (Cycles' prebuilt macOS arm64 deps in ~/silica-build/cycles/cycles/lib/macos_arm64):
//   - OpenVDB headers & libopenvdb.dylib  ($DEPS/openvdb/{include,lib})
//   - oneTBB headers & libtbb.dylib       ($DEPS/tbb/{include,lib})
//   - Imath headers & libImath.dylib      ($DEPS/imath/{include,include/Imath,lib})
//   - Blosc / zlib                        (embedded in libopenvdb.dylib; $DEPS/blosc/lib/libblosc.a
//                                          and system -lz are also available)
//
// Build (from the repository / task root on Apple Silicon macOS):
//
//   DEPS="$HOME/silica-build/cycles/cycles/lib/macos_arm64"
//   clang++ -std=c++17 -O2 -arch arm64 \
//     -I"$DEPS/openvdb/include" \
//     -I"$DEPS/tbb/include" \
//     -I"$DEPS/imath/include" \
//     -I"$DEPS/imath/include/Imath" \
//     silica/tests/tools/make_test_vdb.cpp \
//     -L"$DEPS/openvdb/lib" \
//     -L"$DEPS/tbb/lib" \
//     -L"$DEPS/imath/lib" \
//     -L"$DEPS/blosc/lib" \
//     -L"$DEPS/zlib/lib" \
//     -lopenvdb -ltbb -lImath -lz \
//     -Wl,-rpath,"$DEPS/openvdb/lib" \
//     -Wl,-rpath,"$DEPS/tbb/lib" \
//     -Wl,-rpath,"$DEPS/imath/lib" \
//     -o /tmp/make_test_vdb
//
// Run:
//
//   /tmp/make_test_vdb /tmp/silica_test_vdb

#include <openvdb/openvdb.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

inline float clamp01(float x)
{
  return std::max(0.0f, std::min(1.0f, x));
}

inline float smoothstep(float edge0, float edge1, float x)
{
  const float t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3.0f - 2.0f * t);
}

inline float lerp(float a, float b, float t)
{
  return a + (b - a) * t;
}

// Deterministic 3D lattice hash in [0, 1].
inline float hash3(int ix, int iy, int iz)
{
  uint32_t h = static_cast<uint32_t>(ix) * 374761393u +
               static_cast<uint32_t>(iy) * 668265263u +
               static_cast<uint32_t>(iz) * 2147483647u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h ^= (h >> 16u);
  return static_cast<float>(h & 0x00ffffffu) / static_cast<float>(0x01000000u);
}

// Smooth 3D value noise in [0, 1].
float value_noise3(float x, float y, float z)
{
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const int iz = static_cast<int>(std::floor(z));

  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float fz = z - static_cast<float>(iz);

  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float uz = fz * fz * (3.0f - 2.0f * fz);

  const float c000 = hash3(ix, iy, iz);
  const float c100 = hash3(ix + 1, iy, iz);
  const float c010 = hash3(ix, iy + 1, iz);
  const float c110 = hash3(ix + 1, iy + 1, iz);
  const float c001 = hash3(ix, iy, iz + 1);
  const float c101 = hash3(ix + 1, iy, iz + 1);
  const float c011 = hash3(ix, iy + 1, iz + 1);
  const float c111 = hash3(ix + 1, iy + 1, iz + 1);

  const float c00 = lerp(c000, c100, ux);
  const float c10 = lerp(c010, c110, ux);
  const float c01 = lerp(c001, c101, ux);
  const float c11 = lerp(c011, c111, ux);

  const float c0 = lerp(c00, c10, uy);
  const float c1 = lerp(c01, c11, uy);
  return lerp(c0, c1, uz);
}

// 3-octave 3D fBm in [0, 1].
float fbm3(float x, float y, float z)
{
  float sum = 0.0f;
  float amp = 0.5f;
  float norm = 0.0f;
  float freq = 1.0f;
  for (int i = 0; i < 3; ++i) {
    sum += amp * value_noise3(x * freq, y * freq, z * freq);
    norm += amp;
    freq *= 2.07f;
    amp *= 0.5f;
  }
  return sum / norm;
}

float sample_fog_sphere(const openvdb::Vec3f &p, float radius, float phase = 0.0f)
{
  const float r = p.length();
  if (r >= radius) {
    return 0.0f;
  }
  const float q = r / radius;
  const float base = (1.0f - q * q) * (1.0f - q * q);
  const float n = fbm3(p.x() * 2.3f + 3.1f + phase,
                       p.y() * 2.3f + 7.4f,
                       p.z() * 2.3f + 1.9f);
  const float density = base * (0.45f + 1.15f * n);
  return (density > 1e-3f) ? density : 0.0f;
}

void write_fog_sphere(const std::filesystem::path &out_path,
                      float radius = 1.40f,
                      float center_x = 0.0f,
                      float phase = 0.0f)
{
  constexpr double kVoxelSize = 0.04;
  openvdb::FloatGrid::Ptr density = openvdb::FloatGrid::create(0.0f);
  density->setName("density");
  density->setGridClass(openvdb::GRID_FOG_VOLUME);
  density->setTransform(openvdb::math::Transform::createLinearTransform(kVoxelSize));

  auto acc = density->getAccessor();
  const int half_extent = static_cast<int>(std::ceil((radius + 0.12f) / kVoxelSize));
  const int shift_x = static_cast<int>(std::round(center_x / kVoxelSize));

  for (int k = -half_extent; k <= half_extent; ++k) {
    for (int j = -half_extent; j <= half_extent; ++j) {
      for (int i = -half_extent + shift_x; i <= half_extent + shift_x; ++i) {
        const openvdb::Coord ijk(i, j, k);
        const openvdb::Vec3d ws = density->indexToWorld(ijk);
        const openvdb::Vec3f local(static_cast<float>(ws.x()) - center_x,
                                   static_cast<float>(ws.y()),
                                   static_cast<float>(ws.z()));
        const float val = sample_fog_sphere(local, radius, phase);
        if (val > 0.0f) {
          acc.setValue(ijk, val);
        }
      }
    }
  }

  density->tree().prune(1e-4f);
  openvdb::io::File file(out_path.string());
  openvdb::GridPtrVec grids{density};
  file.write(grids);
  file.close();
}

void write_flame(const std::filesystem::path &out_path)
{
  constexpr double kVoxelSize = 0.04;
  auto xform = openvdb::math::Transform::createLinearTransform(kVoxelSize);

  openvdb::FloatGrid::Ptr density = openvdb::FloatGrid::create(0.0f);
  density->setName("density");
  density->setGridClass(openvdb::GRID_FOG_VOLUME);
  density->setTransform(xform);

  openvdb::FloatGrid::Ptr temperature = openvdb::FloatGrid::create(0.0f);
  temperature->setName("temperature");
  temperature->setGridClass(openvdb::GRID_FOG_VOLUME);
  temperature->setTransform(xform->copy());

  auto d_acc = density->getAccessor();
  auto t_acc = temperature->getAccessor();

  constexpr float kYMin = -1.15f;
  constexpr float kYMax = 1.45f;
  constexpr float kMaxXZ = 1.20f;

  const int i_ext = static_cast<int>(std::ceil(kMaxXZ / kVoxelSize));
  const int j_min = static_cast<int>(std::floor(kYMin / kVoxelSize)) - 2;
  const int j_max = static_cast<int>(std::ceil(kYMax / kVoxelSize)) + 2;

  for (int k = -i_ext; k <= i_ext; ++k) {
    for (int j = j_min; j <= j_max; ++j) {
      for (int i = -i_ext; i <= i_ext; ++i) {
        const openvdb::Coord ijk(i, j, k);
        const openvdb::Vec3d ws = density->indexToWorld(ijk);
        const float x = static_cast<float>(ws.x());
        const float y = static_cast<float>(ws.y());
        const float z = static_cast<float>(ws.z());

        const float h = (y - kYMin) / (kYMax - kYMin);
        if (h <= 0.0f || h >= 1.0f) {
          continue;
        }

        // Coherent lateral lick + radial turbulence.
        const float sway_x = (fbm3(y * 1.9f + 2.3f, 4.1f, 8.7f) - 0.5f) * 0.42f * h;
        const float sway_z = (fbm3(5.9f, y * 1.9f + 6.2f, 1.4f) - 0.5f) * 0.42f * h;
        const float dx = x - sway_x;
        const float dz = z - sway_z;
        const float r = std::sqrt(dx * dx + dz * dz);

        const float base_cup = smoothstep(0.0f, 0.14f, h);
        const float flame_radius = base_cup * lerp(0.86f, 0.18f, std::pow(h, 0.85f));
        const float smoke_radius = base_cup * lerp(0.72f, 0.96f, smoothstep(0.25f, 1.0f, h));

        const float turb = fbm3(x * 3.0f + 1.1f, y * 2.4f - 2.7f, z * 3.0f + 4.5f);

        // Hot core temperature in [0, 1] (scaled in shader by blackbodyKelvin).
        float temp = 0.0f;
        if (flame_radius > 1e-4f) {
          const float rq = r / flame_radius;
          const float radial = 1.0f - smoothstep(0.15f, 1.0f, rq + 0.28f * (turb - 0.5f));
          const float vertical = smoothstep(0.0f, 0.12f, h) * (1.0f - smoothstep(0.45f, 0.92f, h));
          temp = clamp01(0.95f * radial * vertical * (0.78f + 0.44f * turb));
        }

        // Smoke + soot density (lighter in hot lower core, thicker in upper smoke collar).
        float dens = 0.0f;
        if (smoke_radius > 1e-4f) {
          const float sq = r / smoke_radius;
          const float envelope = (1.0f - smoothstep(0.25f, 1.0f, sq + 0.30f * (turb - 0.5f))) *
                                 smoothstep(0.02f, 0.18f, h) *
                                 (1.0f - smoothstep(0.76f, 1.0f, h));
          const float soot_boost = lerp(0.45f, 1.35f, smoothstep(0.20f, 0.70f, h));
          dens = std::max(0.0f, envelope * soot_boost * (0.45f + 1.05f * turb));
        }

        if (dens > 1e-3f) {
          d_acc.setValue(ijk, dens);
        }
        if (temp > 1e-3f) {
          t_acc.setValue(ijk, temp);
        }
      }
    }
  }

  density->tree().prune(1e-4f);
  temperature->tree().prune(1e-4f);

  openvdb::io::File file(out_path.string());
  openvdb::GridPtrVec grids{density, temperature};
  file.write(grids);
  file.close();
}

void write_colored_fog(const std::filesystem::path &out_path)
{
  constexpr double kVoxelSize = 0.04;
  constexpr float kRadius = 1.40f;
  constexpr float kColorPad = 0.10f;  // 2.5 voxels wider so filtered boundary lookups stay clean
  auto xform = openvdb::math::Transform::createLinearTransform(kVoxelSize);

  openvdb::FloatGrid::Ptr density = openvdb::FloatGrid::create(0.0f);
  density->setName("density");
  density->setGridClass(openvdb::GRID_FOG_VOLUME);
  density->setTransform(xform);

  openvdb::Vec3SGrid::Ptr cd = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  cd->setName("Cd");
  cd->setGridClass(openvdb::GRID_UNKNOWN);
  cd->setVectorType(openvdb::VEC_INVARIANT);
  cd->setTransform(xform->copy());

  auto d_acc = density->getAccessor();
  auto c_acc = cd->getAccessor();
  const int half_extent = static_cast<int>(std::ceil((kRadius + kColorPad + 0.08f) / kVoxelSize));

  for (int k = -half_extent; k <= half_extent; ++k) {
    for (int j = -half_extent; j <= half_extent; ++j) {
      for (int i = -half_extent; i <= half_extent; ++i) {
        const openvdb::Coord ijk(i, j, k);
        const openvdb::Vec3d ws = density->indexToWorld(ijk);
        const openvdb::Vec3f p(static_cast<float>(ws.x()),
                               static_cast<float>(ws.y()),
                               static_cast<float>(ws.z()));
        const float r = p.length();
        if (r > kRadius + kColorPad) {
          continue;
        }

        const float dens = sample_fog_sphere(p, kRadius);
        if (dens > 0.0f) {
          d_acc.setValue(ijk, dens);
        }

        const float tx = smoothstep(-1.1f, 1.1f, p.x());
        const float ty = smoothstep(-1.1f, 1.1f, p.y());
        const openvdb::Vec3s warm(0.95f, 0.35f, 0.18f);
        const openvdb::Vec3s cool(0.16f, 0.62f, 0.95f);
        openvdb::Vec3s col = warm * (1.0f - tx) + cool * tx;
        col[1] = clamp01(col[1] + 0.22f * ty);
        c_acc.setValue(ijk, col);
      }
    }
  }

  density->tree().prune(1e-4f);
  cd->tree().prune(openvdb::Vec3s(1e-4f));

  openvdb::io::File file(out_path.string());
  openvdb::GridPtrVec grids{density, cd};
  file.write(grids);
  file.close();
}

void write_velocity_fog(const std::filesystem::path &out_path)
{
  constexpr double voxel_size = 0.04;
  auto transform = openvdb::math::Transform::createLinearTransform(voxel_size);
  auto density = openvdb::FloatGrid::create(0.0f);
  density->setName("density");
  density->setGridClass(openvdb::GRID_FOG_VOLUME);
  density->setTransform(transform);
  auto velocity = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  velocity->setName("vel");
  velocity->setVectorType(openvdb::VEC_INVARIANT);
  velocity->setTransform(transform->copy());
  auto vx = openvdb::FloatGrid::create(0.0f);
  auto vy = openvdb::FloatGrid::create(0.0f);
  auto vz = openvdb::FloatGrid::create(0.0f);
  vx->setName("vel.x");
  vy->setName("vel.y");
  vz->setName("vel.z");
  vx->setTransform(transform->copy());
  vy->setTransform(transform->copy());
  vz->setTransform(transform->copy());
  auto d = density->getAccessor();
  auto v = velocity->getAccessor();
  auto x = vx->getAccessor();
  auto y = vy->getAccessor();
  auto z = vz->getAccessor();
  for (int k = -32; k <= 32; ++k) {
    for (int j = -32; j <= 32; ++j) {
      for (int i = -42; i <= 42; ++i) {
        const openvdb::Coord coord(i, j, k);
        const openvdb::Vec3d world = density->indexToWorld(coord);
        const openvdb::Vec3f p(static_cast<float>(world.x()),
                               static_cast<float>(world.y()),
                               static_cast<float>(world.z()));
        const float value = sample_fog_sphere(p, 1.0f);
        if (value > 0.0f) {
          d.setValue(coord, value);
        }
        /* Semi-Lagrangian backward advection samples velocity at the advected shading point,
         * so velocity must extend beyond the still density sphere along the motion direction. */
        if (std::fabs(p.x()) <= 1.6f && (p.y() * p.y() + p.z() * p.z()) <= 1.15f * 1.15f) {
          v.setValue(coord, openvdb::Vec3s(24.0f, 0.0f, 0.0f));
          x.setValue(coord, 24.0f);
          y.setValue(coord, 0.0f);
          z.setValue(coord, 0.0f);
        }
      }
    }
  }
  openvdb::io::File file(out_path.string());
  openvdb::GridPtrVec grids{density, velocity, vx, vy, vz};
  file.write(grids);
  file.close();
}

}  // namespace

int main(int argc, char **argv)
{
  openvdb::initialize();

  const std::filesystem::path out_dir = (argc > 1) ? std::filesystem::path(argv[1]) :
                                                     std::filesystem::path("/tmp/silica_test_vdb");
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::cerr << "Failed to create output directory " << out_dir << ": " << ec.message() << "\n";
    return 1;
  }

  const auto fog_path = out_dir / "fog_sphere.vdb";
  const auto flame_path = out_dir / "flame.vdb";
  const auto cd_path = out_dir / "colored_fog.vdb";
  const auto seq1_path = out_dir / "anim_fog.0001.vdb";
  const auto seq2_path = out_dir / "anim_fog.0002.vdb";
  const auto velocity_path = out_dir / "velocity_fog.vdb";

  write_fog_sphere(fog_path, 1.40f, 0.0f, 0.0f);
  write_flame(flame_path);
  write_colored_fog(cd_path);
  write_fog_sphere(seq1_path, 1.15f, -0.45f, 0.0f);
  write_fog_sphere(seq2_path, 1.15f, 0.45f, 3.5f);
  write_velocity_fog(velocity_path);

  std::cout << "Wrote OpenVDB test assets to " << out_dir.string() << ":\n"
            << "  " << fog_path.filename().string() << " (density)\n"
            << "  " << flame_path.filename().string() << " (density, temperature)\n"
            << "  " << cd_path.filename().string() << " (density, Cd)\n"
            << "  " << seq1_path.filename().string() << ", " << seq2_path.filename().string()
            << " (density sequence)\n"
            << "  " << velocity_path.filename().string() << " (density, vel, vel.x/.y/.z)\n";
  return 0;
}
