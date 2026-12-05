#!/bin/zsh
# Build Autodesk's open-source MayaHydra (github.com/Autodesk/maya-hydra, Apache-2.0) at the tag that
# MayaUSD 0.38.0 ships in Maya 2027.3 (v0.8.3), against what Maya 2027.3 already has installed, so
# Moldavite's Cycles viewport can run on a MayaHydra we can fix.
#
#   zsh spike/mayahydra/build-mayahydra.zsh [WORK_DIR]
#
# WORK_DIR defaults to ~/silica-build/mayahydra (outside the iCloud-synced ~/Documents). Inputs:
# - the source: shallow clone of v0.8.3 with its lib/hydra-viewport-toolbox submodule (~126 MB);
# - USD 25.11: the SDK that spike/cycles/build-cycles-maya.zsh assembles from MayaUSD's own USD
#   (~/silica-build/cycles/maya-usd-sdk: devkit headers + pxrConfig.cmake + links to MayaUSD's dylibs).
#   MayaHydra's CMake then retargets every USD library to MayaUSD's bundle (HYDRA-2506), so one USD
#   runtime is loaded in Maya;
# - MayaUSD 0.38.0's include/ and lib/ (mayaUsdAPI), Maya 2027.3's include/;
# - UFE headers from the Maya 2027.3 Devkit. The Devkit DMG is NOT downloaded here: put
#   Autodesk_Maya_2027_3_Update_DEVKIT_Mac.dmg (705,379,017 bytes, from aps.autodesk.com > Maya >
#   "Maya SDK DevKit downloads") into WORK_DIR/devkit-2027.3/. It is mounted read-only and only
#   devkit/ufe is copied out (to WORK_DIR/devkit/ufe);
# - patches: every spike/mayahydra/*.patch, in name order (mayahydra-silica.patch: Moldavite's changes).
#
# arm64 only (Autodesk ships x86_64+arm64), RelWithDebInfo (crash stacks with line numbers), no
# tests, warnings not fatal (Xcode 27 warns where Autodesk's compiler did not), no Hydra Scene
# Browser (needs the Devkit's Qt; Moldavite does not use it). Result: WORK_DIR/install
# (lib/maya/mayaHydra.bundle, lib/libmayaHydraLib.dylib, libflowViewport, libhvt, lib/usd plugInfo,
# scripts, renderDesc, mayaHydra.mod). How it replaces Autodesk's copy in Maya: see
# spike/mayahydra/README.md.
set -euo pipefail

here="${0:A:h}"
work="${1:-$HOME/silica-build/mayahydra}"
tag="v0.8.3"
commit="422d08ae"   # v0.8.3 = "HYDRA-2576 : Updating changelog for v0.8.3 (#556)"
hvt_commit="acd7cde9f278a0b80570a884d19f2c8e743addd0"
maya_location="${MAYA_LOCATION_DIR:-/Applications/Autodesk/maya2027}"
mayausd="${MAYAUSD_DIR:-/Applications/Autodesk/mayausd/maya2027/0.38.0_202610071136-3abe23c/mayausd/MayaUSD}"
usd_sdk="${USD_SDK_DIR:-$HOME/silica-build/cycles/maya-usd-sdk}"
dmg="$work/devkit-2027.3/Autodesk_Maya_2027_3_Update_DEVKIT_Mac.dmg"
src="$work/maya-hydra"
build="$work/build"
install="$work/install"
py="$maya_location/Maya.app/Contents/Frameworks/Python.framework/Versions/3.13"

[[ -f "$usd_sdk/pxrConfig.cmake" ]] || { echo "no USD SDK at $usd_sdk (spike/cycles/build-cycles-maya.zsh makes it)" >&2; exit 1; }
mkdir -p "$work"

# 1. Source at v0.8.3 (shallow), the toolbox submodule at the commit v0.8.3 records.
if [[ ! -d "$src/.git" ]]; then
  git clone --depth 1 --branch "$tag" https://github.com/Autodesk/maya-hydra.git "$src"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == ${commit}* ]] || { echo "$src is not at $tag ($commit)" >&2; exit 1; }
git -C "$src" submodule update --init --depth 1
[[ "$(git -C "$src/lib/hydra-viewport-toolbox" rev-parse HEAD)" == "$hvt_commit" ]] || {
  echo "hydra-viewport-toolbox is not at $hvt_commit" >&2; exit 1; }
# Our patches (mayahydra-silica.patch). The tree is either clean v0.8.3 (apply them) or exactly
# v0.8.3 + the patches (a rebuild); anything else is an edit that is not in a patch file yet.
patches=("$here"/*.patch(N))
if (( ${#patches} )); then
  if git -C "$src" diff --quiet; then
    for patch in $patches; do git -C "$src" apply "$patch"; echo "applied ${patch:t}"; done
  elif [[ "$(git -C "$src" diff)" == "$(cat $patches)" ]]; then
    echo "patches already applied: ${patches:t}"
  else
    echo "$src differs from ${patches:t}: regenerate the patch (git -C $src diff)" >&2
    exit 1
  fi
fi

# 2. UFE headers from the Devkit DMG (mounted read-only, only devkit/ufe copied).
if [[ ! -f "$work/devkit/ufe/include/ufe/ufe.h" ]]; then
  [[ -f "$dmg" ]] || { echo "put the Maya 2027.3 Devkit DMG at $dmg first" >&2; exit 1; }
  mnt="$(mktemp -d /tmp/maya-devkit-mnt.XXXXXX)"
  hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$mnt" "$dmg" >/dev/null
  trap 'hdiutil detach "$mnt" -quiet 2>/dev/null; rmdir "$mnt" 2>/dev/null' EXIT
  ufe="$(find "$mnt" -maxdepth 4 -type d -path "*/devkit/ufe" | head -1)"
  [[ -n "$ufe" && -f "$ufe/include/ufe/ufe.h" ]] || { echo "no devkit/ufe in $dmg" >&2; exit 1; }
  mkdir -p "$work/devkit"
  ditto "$ufe" "$work/devkit/ufe"
  hdiutil detach "$mnt" -quiet; rmdir "$mnt"; trap - EXIT
fi

# 3. Configure, build, install.
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_INSTALL_PREFIX="$install" \
  -DMAYA_LOCATION="$maya_location" -DMAYAUSD_LOCATION="$mayausd" -DPXR_USD_LOCATION="$usd_sdk" \
  -DMAYA_DEVKIT_LOCATION="$work/devkit" -DUFE_INCLUDE_ROOT="$work/devkit/ufe/include" \
  -DUFE_LIB_ROOT="$maya_location/Maya.app/Contents/MacOS" \
  -DBUILD_ARM64=ON -DBUILD_TESTS=OFF -DBUILD_STRICT_MODE=OFF \
  -DCMAKE_PROJECT_maya-hydra_INCLUDE="$here/find-opengl.cmake" \
  -DPython_EXECUTABLE="$maya_location/Maya.app/Contents/bin/mayapy" \
  -DPYTHON_INCLUDE_DIR="$py/include/python3.13" -DPYTHON_LIBRARIES="$py/lib/libpython3.13.dylib" \
  -DMAYAHYDRA_GIT_COMMIT="$(git -C "$src" rev-parse HEAD)" -DMAYAHYDRA_GIT_BRANCH="$tag-silica"
cmake --build "$build" --parallel "${MAYAHYDRA_JOBS:-$(sysctl -n hw.ncpu)}"
cmake --install "$build"
# Autodesk's MayaUSD package leaves out the Flow Viewport API examples (three Maya plug-ins and a
# Hydra procedural) and the examples' shader discovery plug-in; so do we (one set of USD plug-ins,
# as in Maya).
rm -rf "$install"/lib/maya/mayaHydra{CustomShadersNode,FlowViewportAPILocator,FootPrintNode}.bundle \
       "$install"/lib/usd/{flowViewportShadersDiscoveryPlugin,simpleHydraGenerativeProcedural}
# Search paths. CMake puts every link directory before MayaHydra's own relative entries
# (INSTALL_RPATH_USE_LINK_PATH), and MayaUSD's lib/ holds Autodesk's libmayaHydraLib, libflowViewport,
# libhvt and libufeExtensions under the same @rpath names: our bundle would run Autodesk's libraries.
# Autodesk's own binaries have the same order, but their link directories are build-machine paths
# that do not exist here. So: our own directory first, then MayaUSD's USD and lib (mayaUsdAPI) and
# Maya's (UFE), absolute; never the USD SDK (~/silica-build/cycles), which only served the build.
mayausd_usd_lib="${mayausd:h}/USD/lib"
fix_rpaths() {  # FILE OWN_DIR_RPATH
  local f=$1 own=$2 r
  for r in ${(f)"$(otool -l "$f" | awk '$1 == "cmd" && $2 == "LC_RPATH" {getline; getline; print $2}')"}; do
    if [[ -n "$r" ]]; then install_name_tool -delete_rpath "$r" "$f"; fi
  done
  for r in "$own" "$mayausd_usd_lib" "$mayausd/lib" "$maya_location/Maya.app/Contents/MacOS"; do
    install_name_tool -add_rpath "$r" "$f"
  done
  codesign --force --sign - "$f"
}
for f in "$install"/lib/maya/*.bundle; do fix_rpaths "$f" @loader_path/..; done
for f in "$install"/lib/*.dylib(.); do fix_rpaths "$f" @loader_path; done
# What this build was made for. Moldavite reads it (maya_scripts/silica_mayahydra.py): the installer
# writes the MAYAHYDRA module section only for this MayaUSD, and Moldavite's startup check removes
# the section when Maya runs another one. The plug-in itself refuses to initialize then
# (silicaRuntimeProblem in mayahydra-silica.patch).
macro() { awk -v k="$2" '$1 == "#define" && $2 == k {print $3}' "$1"; }
mh="$mayausd/include/mayaUsd/mayaUsd.h"
pxr_h="$usd_sdk/include/pxr/pxr.h"
patch_list=""
for patch in $patches; do
  patch_list+="${patch_list:+, }{\"name\": \"${patch:t}\", \"sha256\": \"$(shasum -a 256 "$patch" | cut -d' ' -f1)\"}"
done
cat > "$install/silica-mayahydra.json" <<JSON
{
  "mayahydra": "0.8.3",
  "source": "$tag $(git -C "$src" rev-parse HEAD)",
  "patches": [$patch_list],
  "maya": "$(awk '/^version:/{print $2}' "$maya_location/cut-info.yaml")",
  "mayausd_version": "$(macro "$mh" MAYAUSD_MAJOR_VERSION).$(macro "$mh" MAYAUSD_MINOR_VERSION).$(macro "$mh" MAYAUSD_PATCH_LEVEL)",
  "mayausd_lib": "${mayausd:A}/lib",
  "usd_version": "$(macro "$pxr_h" PXR_MAJOR_VERSION).$(macro "$pxr_h" PXR_MINOR_VERSION).$(macro "$pxr_h" PXR_PATCH_VERSION)",
  "usd_lib": "${mayausd_usd_lib:A}",
  "built": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

# Apache-2.0: the licences travel with the binaries (our changes are the patches named above).
mkdir -p "$install/licenses"
cp "$src/doc/LICENSE.md" "$install/licenses/maya-hydra-LICENSE.md"
cp "$src/lib/hydra-viewport-toolbox/LICENSE" "$install/licenses/hydra-viewport-toolbox-LICENSE"

# 4. A module that takes MayaUSD's MAYAHYDRA module's place: Maya keeps the first module of a name
#    found on MAYA_MODULE_PATH, so with WORK_DIR/modules first, Autodesk's lib/maya is not on the
#    plug-in path, and our lib/usd (mayaHydraLib's plugInfo) and scripts come before MayaUSD's.
#    The MAYAHYDRA section of MayaUSD 0.38.0's mayausd.mod without its empty "icons:" style lines
#    (an empty "name:" line made Maya drop the lines after it). Phase 1 test use only: how it
#    coexists with Autodesk's copy for users is phase 2.
mkdir -p "$work/modules"
cat > "$work/modules/mayaHydraSilica.mod" <<EOF
+ MAYAHYDRA 0.8.3 $install
plug-ins: lib/maya
scripts: scripts
PXR_PLUGINPATH_NAME+:=lib/usd
MAYA_RENDER_DESC_PATH+:=renderDesc
PYTHONPATH+:=scripts
EOF
echo "MayaHydra: $install/lib/maya/mayaHydra.bundle"
echo "use it:    MAYA_MODULE_PATH=$work/modules (then: mayapy ${here}/verify_mayahydra_build.py $work)"
