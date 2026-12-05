#!/bin/zsh
# Build standalone Apple Silicon MetalFX Spatial Scaler helper (zero external dependencies).
set -euo pipefail

project_dir="${0:A:h}"
# The folder silica_pipeline.metalfx_upscale_path() reads: $SILICA_BIN_DIR, else the project's bin.
bin_dir="${SILICA_BIN_DIR:-$project_dir/bin}"
bin_dir="${bin_dir/#\~/$HOME}"
mkdir -p "$bin_dir"
binary=$(mktemp "$bin_dir/.silica-metalfx-upscale.XXXXXX")
trap 'rm -f -- "$binary"' EXIT

xcrun clang++ -std=c++17 -O2 -fobjc-arc -arch arm64 \
    "$project_dir/native/metalfx_upscale.mm" \
    -framework Foundation -framework Metal -framework MetalFX \
    -o "$binary"
chmod 755 "$binary"
mv -f -- "$binary" "$bin_dir/silica-metalfx-upscale"
echo "Built: $bin_dir/silica-metalfx-upscale"
