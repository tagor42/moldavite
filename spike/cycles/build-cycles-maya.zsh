#!/bin/zsh
# Build Cycles (Metal) and its Hydra render delegate (hdCycles) against the USD that ships with
# MayaUSD, so the delegate can be loaded inside Maya 2027.3.
#
#   zsh spike/cycles/build-cycles-maya.zsh [WORK_DIR]
#
# WORK_DIR defaults to ~/silica-build/cycles (kept outside the iCloud-synced ~/Documents). Downloads the
# Cycles source (github.com/blender/cycles, pinned commit) and Blender's precompiled macOS arm64
# libraries (projects.blender.org/blender/lib-macos_arm64, ~2.4 GB with git LFS), then applies
# hdcycles-viewport.patch: viewport resolution divider/pixel size with upscaling on macOS, no auto
# tiles, the CYCLES_HYDRA_TIMING_LOG timing log (images handed to Hydra, and the draws that read
# them), and Arnold-matching spot lights (cone measured from
# the light centre, cosine_power falloff from the "cycles:shaping:conePower" primvar) and the
# CYCLES_HYDRA_SNAPSHOT_DIR snapshots of finished viewport images (measurements), a real (empty)
# Hydra resource registry (MayaHydra crashed Maya on the null one when a viewport left Cycles), and
# cameras that follow the window policy MayaHydra derives from Maya's Film Fit (hdCycles always fit
# the whole film into the viewport) and drop their aperture when depth of field is turned off, and
# Moldavite's per-object flags (constant "cycles:visibility:*", "cycles:is_holdout" and
# "cycles:is_shadow_catcher" primvars, as the final-frame driver reads them) on every geometry
# object, with the approximate shadow catcher in the viewport's session, and a black background
# without a dome light (stock hdCycles lit a scene without lights with a 0.5 grey sky; the final
# frame and Arnold render it black), and HdCyclesSetImageCallback (exported): a host callback after
# each image reaches Hydra, which Moldavite's scene index uses to redraw Maya's viewport at once
# instead of on MayaHydra's 0.1 s timer, and motion blur for the final-frame driver: the render
# settings cycles:shutter_open / cycles:shutter_close (frames around the stage time; not offered
# to hosts, the viewport shows no motion blur) turn Cycles' motion blur on, and the camera, object
# and instance transforms and curve points are read over the shutter, and a viewport restart when
# Cycles' render thread uploads a scene edit before the Hydra render pass sees it
# (SessionParams::reset_on_scene_update, set by hdCycles only: the edit was accumulated into the
# running image), with the timing log's 'final' counting the tile's real samples, and the
# viewport's memory limits (a Maya with a large scene went to 49 GB on a 36 GB Mac): the
# concurrent integrator states are capped at the device baseline instead of growing to 4x into
# memory Metal reports free (SILICA_VP_CONCURRENT_STATES_MAX=n sets another cap, 0 restores Cycles'
# adaptive behaviour; the user's own CYCLES_CONCURRENT_STATES_MAX wins; util/viewport_memory.h,
# device/queue.cpp), and the tiled, mip-mapped .tx texture cache is generated (SILICA_TX_CACHE
# unset: one central folder ~/Library/Caches/Silica/cycles-tx, never next to the user's textures,
# and off without HOME; off: not generated; a folder path: that folder; a .tx that cannot be
# written falls back to loading the source image whole), at most SILICA_TX_JOBS (default 2)
# generations at a time (Cycles started one per image at once: ~350 MB each at 4096^2, 80 textures
# ~10 GB; a waiting generation notices a scene cancel). All for the viewport's own session only,
# never the final-frame driver's. Displacement reads the finest mip level of a .tx (zero UV
# differentials in kernel/geom/shader_data.h shader_setup_from_displace; upstream filtered by the
# triangle size, so the viewport displaced a blurred map unlike the untiled final frame). The
# kernel also carries Moldavite's Arnold matches (both sessions): Arnold's Oren-Nayar for a negative
# diffuse_roughness, the shadow terminator term of Chiang et al. 2019 on the specular lobes over a
# bump or normal map (kernel/closure/bsdf.h), and OpenPBR fuzz on the unbumped normal for a negative
# sheen_roughness (kernel/svm/closure.h). Then
# cycles-final-driver.patch: the silica-cycles-render final-frame driver (USD stage -> beauty, AOVs,
# Cryptomatte and light-group EXRs at the plugin's paths; --serve keeps the session for Auto-IPR),
# USD material paths as Cycles shader names (Cryptomatte material names), face-varying and uniform
# normals as Cycles corner normals (hard edges), the "cycles:subdivision:level" primvar
# (subdivision without a viewer refine level), deforming mesh points over the motion blur shutter,
# the driver's --shutter (motion blur over [--time, --time + shutter], Moldavite's window), and the
# displacement method from Moldavite's "silica:displacement_method" on the displacement node (true
# displacement; hdCycles left Cycles' bump default), and the point compaction of triangle meshes
# that use only part of their point arrays (MayaHydra's render items hold the whole shape's
# vertex buffer: the used points are remapped to a dense range and vertex-interpolated arrays
# gather through the same remap, built once per topology; hydra/mesh_compact.h; in a viewport
# session SILICA_VP_MESH_COMPACT=0 turns it off).
set -euo pipefail

here="${0:A:h}"
work="${1:-$HOME/silica-build/cycles}"
cycles_commit="6ea3d9bcd81a24e880f3b0cb71863cc8077c3288"
mayausd_usd="${MAYAUSD_USD_DIR:-/Applications/Autodesk/mayausd/maya2027/0.38.0_202610071136-3abe23c/mayausd/USD}"
maya_location="${MAYA_LOCATION_DIR:-/Applications/Autodesk/maya2027}"
sdk="$work/maya-usd-sdk"

mkdir -p "$work"
cd "$work"

# 1. Cycles source at the evaluated commit
if [[ ! -d cycles ]]; then
  git clone --depth 1 https://github.com/blender/cycles.git
fi
git -C cycles fetch --depth 1 origin "$cycles_commit"
git -C cycles checkout -q "$cycles_commit"
for patch in hdcycles-viewport.patch cycles-final-driver.patch; do
  if git -C cycles apply --reverse --check "$here/$patch" 2>/dev/null; then
    echo "$patch already applied"
  else
    git -C cycles apply "$here/$patch"
  fi
done

# 2. Blender precompiled libraries (shallow, LFS filters passed per command, no global git config change)
git -C cycles config submodule.lib/macos_arm64.update checkout
git -C cycles -c "filter.lfs.smudge=git-lfs smudge -- %f" -c "filter.lfs.process=git-lfs filter-process" \
  -c "filter.lfs.required=true" -c "filter.lfs.clean=git-lfs clean -- %f" \
  submodule update --init --depth 1 lib/macos_arm64

# 2b. Blender's prebuilt OpenImageIO links libheif (LGPL) statically; rebuild it without HEIF/AVIF
#     and install it over the prebuilt copy (licence; see build-oiio-noheif.zsh).
zsh "$here/build-oiio-noheif.zsh" "$work"

# 3. A USD "install" assembled from MayaUSD: devkit headers/cmake + links to Maya's USD dylibs.
#    OpenImageIO/OpenEXR/Alembic headers and Maya's OIIO 2.5 dylibs are removed so Cycles uses
#    Blender's OIIO 3.x (its own install name, so both can live in the Maya process). TBB and
#    OpenSubdiv stay Maya's: one TBB runtime per process.
rm -rf "$sdk"
mkdir -p "$sdk/lib"
tar -xzf "$mayausd_usd/devkit.tgz" -C "$sdk"
cp "$mayausd_usd/pxrConfig.cmake" "$sdk/"
for f in "$mayausd_usd"/lib/*.dylib; do ln -sf "$f" "$sdk/lib/"; done
for d in usd python; do [[ -e "$mayausd_usd/lib/$d" ]] && ln -sfn "$mayausd_usd/lib/$d" "$sdk/lib/$d"; done
for d in libraries resources plugin python bin; do [[ -e "$mayausd_usd/$d" ]] && ln -sfn "$mayausd_usd/$d" "$sdk/$d"; done
rm -rf "$sdk/include/OpenImageIO" "$sdk/include/OpenEXR" "$sdk/include/Alembic"
rm -f "$sdk"/lib/libOpenImageIO*.dylib

# 4. Configure, build, install (OSL and NanoVDB are disabled by Cycles when USD comes from outside)
cmake -S cycles -B build-maya -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPXR_ROOT="$sdk" -DPXR_USD_LOCATION="$sdk" -DMAYA_LOCATION="$maya_location" \
  -DWITH_CYCLES_HYDRA_RENDER_DELEGATE=ON -DWITH_CYCLES_DEVICE_METAL=ON \
  -DCMAKE_INSTALL_PREFIX="$work/install-maya"
cmake --build build-maya --parallel
cmake --install build-maya

# The tools' @loader_path/../lib rpath points at the libraries CMake just installed.
oiio_dep_bin="$work/cycles/lib/macos_arm64/openimageio/bin"
install_bin="$work/install-maya/bin"
mkdir -p "$install_bin"
for tool in oiiotool maketx; do (
  if [[ ! -x "$oiio_dep_bin/$tool" ]]; then
    echo "Cycles install: missing executable $oiio_dep_bin/$tool" >&2
    exit 1
  fi
  # Replace the executable atomically to preserve its signature on repeated installs.
  staged_tool="$(mktemp "$install_bin/.$tool.XXXXXX")"
  trap 'rm -f -- "$staged_tool"' EXIT
  cp -p "$oiio_dep_bin/$tool" "$staged_tool"
  check_arg=--version
  [[ "$tool" != maketx ]] || check_arg=--help
  if ! check_output="$(env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH "$staged_tool" "$check_arg" 2>&1)"; then
    echo "Cycles install: $install_bin/$tool did not start with the installed libraries in $work/install-maya/lib." >&2
    print -r -- "$check_output" >&2
    exit 1
  fi
  mv -f -- "$staged_tool" "$install_bin/$tool"
); done

# 5. MayaHydra's way in (install-maya-module.zsh puts the hydra folder on MAYA_PXR_PLUGINPATH_NAME):
#    a mayaUsdPlugInfo.json whose version check keeps a MayaUSD with another USD from loading it.
usd_version="$(awk '/define PXR_MAJOR_VERSION/{a=$3} /define PXR_MINOR_VERSION/{b=$3} /define PXR_PATCH_VERSION/{c=$3} END{print a "." b "." c}' "$sdk/include/pxr/pxr.h")"
print -r -- "{\"MayaUsdIncludes\": [{\"PlugPath\": \".\", \"VersionCheck\": {\"Python\": \"3\", \"USD\": \"$usd_version\"}}]}" \
  > "$work/install-maya/hydra/mayaUsdPlugInfo.json"

# 6. Moldavite's Hydra scene index for the Cycles viewport (Moldavite's light values over MayaHydra's).
zsh "$here/../../hydra/build-silica-hydra.zsh" "$work"

# 7. Maya Fluids OpenVDB writer (uses Blender's OpenVDB + TBB from $work/cycles/lib/macos_arm64).
SILICA_CYCLES_DIR="$work" zsh "$here/../../build-vdb-write.zsh"

# The standalone app expects Python at @executable_path/../Frameworks
[[ -e "$work/Frameworks" ]] || ln -s "$maya_location/Maya.app/Contents/Frameworks" "$work/Frameworks"
echo "hdCycles: $work/install-maya/hydra/hdCycles.dylib"
echo "final-frame driver: $work/install-maya/silica-cycles-render"
