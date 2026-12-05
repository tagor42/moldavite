#!/bin/zsh
# Build the fluid OpenVDB writer against Blender/Cycles' arm64 dependency bundle.
set -euo pipefail

project_dir="${0:A:h}"
cycles_dir="${SILICA_CYCLES_DIR:-$HOME/silica-build/cycles}"
deps="$cycles_dir/cycles/lib/macos_arm64"
bin_dir="${SILICA_BIN_DIR:-$project_dir/bin}"
mkdir -p "$bin_dir"
binary=$(mktemp "$bin_dir/.silica-vdb-write.XXXXXX")
trap 'rm -f -- "$binary"' EXIT

xcrun clang++ -std=c++17 -O2 -arch arm64 \
    -I"$deps/openvdb/include" -I"$deps/tbb/include" \
    -I"$deps/imath/include" -I"$deps/imath/include/Imath" \
    "$project_dir/native/silica_vdb_write.cpp" \
    -L"$deps/openvdb/lib" -L"$deps/tbb/lib" -L"$deps/imath/lib" \
    -lopenvdb -ltbb -lImath -lz \
    -Wl,-rpath,"$deps/openvdb/lib" \
    -Wl,-rpath,"$deps/tbb/lib" \
    -Wl,-rpath,"$deps/imath/lib" \
    -Wl,-rpath,@loader_path/../../cycles/install-maya/lib \
    -o "$binary"
chmod 755 "$binary"
mv -f -- "$binary" "$bin_dir/silica-vdb-write"
echo "Built: $bin_dir/silica-vdb-write"
