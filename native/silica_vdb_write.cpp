// Convert maya_fluid_vdb.py's dense little-endian float32 handoff to OpenVDB.
#include <openvdb/openvdb.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string read_file(const char *path)
{
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error(std::string("cannot read ") + path);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::array<double, 3> triple(const std::string &json, const char *key)
{
  const std::regex pattern(std::string("\"") + key +
                           "\"\\s*:\\s*\\[([^,]+),([^,]+),([^\\]]+)\\]");
  std::smatch match;
  if (!std::regex_search(json, match, pattern)) throw std::runtime_error(std::string("missing ") + key);
  return {std::stod(match[1]), std::stod(match[2]), std::stod(match[3])};
}

float sample(const std::string &raw, size_t byte_offset)
{
  if (byte_offset + 4 > raw.size()) throw std::runtime_error("grid data truncated");
  const auto *p = reinterpret_cast<const unsigned char *>(raw.data() + byte_offset);
  const uint32_t bits = uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
                        (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  float value;
  static_assert(sizeof(value) == sizeof(bits), "float32 required");
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc != 4) {
    std::cerr << "usage: silica-vdb-write HEADER.json GRIDS.raw OUTPUT.vdb\n";
    return 2;
  }
  try {
    const std::string json = read_file(argv[1]);
    const std::string raw = read_file(argv[2]);
    const auto dims = triple(json, "resolution");
    const auto voxel = triple(json, "voxel_size");
    const auto origin = triple(json, "origin");
    const int nx = int(dims[0]), ny = int(dims[1]), nz = int(dims[2]);
    if (nx < 1 || ny < 1 || nz < 1 || nx != dims[0] || ny != dims[1] || nz != dims[2] ||
        voxel[0] <= 0 || voxel[1] <= 0 || voxel[2] <= 0)
      throw std::runtime_error("invalid fluid dimensions");
    const size_t count = size_t(nx) * size_t(ny) * size_t(nz);
    const std::regex entry("\\{\"name\":\"([A-Za-z0-9_]+)\",\"offset\":([0-9]+),\"type\":\"(float|vec3s)\"\\}");
    const openvdb::Mat4R matrix(voxel[0], 0.0, 0.0, 0.0, 0.0, voxel[1], 0.0, 0.0,
                                0.0, 0.0, voxel[2], 0.0, origin[0], origin[1], origin[2], 1.0);
    openvdb::initialize();
    openvdb::GridPtrVec grids;
    for (auto it = std::sregex_iterator(json.begin(), json.end(), entry);
         it != std::sregex_iterator(); ++it) {
      const std::string name = (*it)[1], type = (*it)[3];
      const size_t offset = std::stoull((*it)[2]);
      const size_t components = type == "float" ? 1 : 3;
      if (offset > raw.size() || count > (raw.size() - offset) / (components * 4))
        throw std::runtime_error("grid offset exceeds raw data");
      if (type == "float") {
        auto grid = openvdb::FloatGrid::create(0.0f);
        grid->setName(name);
        grid->setGridClass(openvdb::GRID_FOG_VOLUME);
        grid->setTransform(openvdb::math::Transform::createLinearTransform(matrix));
        auto accessor = grid->getAccessor();
        for (int z = 0; z < nz; ++z) for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
          const size_t i = (size_t(z) * ny + y) * nx + x;
          const float value = sample(raw, offset + i * 4);
          if (value != 0.0f) accessor.setValue(openvdb::Coord(x, y, z), value);
        }
        grids.push_back(grid);
      }
      else {
        auto grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
        grid->setName(name);
        grid->setVectorType(openvdb::VEC_INVARIANT);
        grid->setTransform(openvdb::math::Transform::createLinearTransform(matrix));
        auto accessor = grid->getAccessor();
        for (int z = 0; z < nz; ++z) for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
          const size_t i = (size_t(z) * ny + y) * nx + x;
          const openvdb::Vec3s value(sample(raw, offset + (i * 3 + 0) * 4),
                                     sample(raw, offset + (i * 3 + 1) * 4),
                                     sample(raw, offset + (i * 3 + 2) * 4));
          if (value != openvdb::Vec3s(0.0f)) accessor.setValue(openvdb::Coord(x, y, z), value);
        }
        grids.push_back(grid);
      }
    }
    if (grids.empty()) throw std::runtime_error("no grids in header");
    openvdb::io::File file(argv[3]);
    file.write(grids);
    file.close();
    return 0;
  }
  catch (const std::exception &error) {
    std::cerr << "silica-vdb-write: " << error.what() << '\n';
    return 1;
  }
}
