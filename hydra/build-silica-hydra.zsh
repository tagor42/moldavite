#!/bin/zsh
# Build Moldavite's Hydra scene index (silica_scene_index.cpp) against the MayaUSD USD the Cycles
# build uses and install it next to hdCycles, where MayaHydra already looks (the hydra folder's
# plugInfo.json includes */resources/):
#   <cycles>/install-maya/hydra/silicaSceneIndex.dylib
#   <cycles>/install-maya/hydra/silicaSceneIndex/resources/plugInfo.json
#
#   zsh hydra/build-silica-hydra.zsh [CYCLES_DIR]     (default: $SILICA_CYCLES_DIR or ~/silica-build/cycles)
set -euo pipefail

here=${0:A:h}
work=${1:-${SILICA_CYCLES_DIR:-$HOME/silica-build/cycles}}
sdk="$work/maya-usd-sdk"
hydra="$work/install-maya/hydra"
python_include=/Applications/Autodesk/maya2027/Maya.app/Contents/Frameworks/Python.framework/Versions/3.13/include/python3.13
maya_include=/Applications/Autodesk/maya2027/include  # MStatus only (inline); no Maya library is linked
[[ -d "$sdk/include/pxr" ]] || { echo "build-silica-hydra: no USD SDK at $sdk (run spike/cycles/build-cycles-maya.zsh)" >&2; exit 1; }
[[ -d "$hydra" ]] || { echo "build-silica-hydra: no Cycles hydra folder at $hydra" >&2; exit 1; }

tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
clang++ -std=c++17 -O2 -fPIC -shared -arch arm64 -mmacosx-version-min=14.0 -DNDEBUG \
  -I"$sdk/include" -I"$python_include" -I"$maya_include" -o "$tmp/silicaSceneIndex.dylib" "$here/silica_scene_index.cpp" \
  -L"$sdk/lib" -lusd_hd -lusd_hdsi -lusd_hf -lusd_tf -lusd_vt -lusd_sdf -lusd_js -lusd_plug -lusd_arch -lusd_gf -lusd_trace -lusd_work -lusd_usd -lusd_usdUtils -lusd_usdImaging \
  -Wl,-rpath,"$sdk/lib" -Wl,-install_name,@rpath/silicaSceneIndex.dylib -undefined dynamic_lookup
mkdir -p "$hydra/silicaSceneIndex/resources"
mv -f "$tmp/silicaSceneIndex.dylib" "$hydra/silicaSceneIndex.dylib"
cp "$here/silicaSceneIndex.plugInfo.json" "$hydra/silicaSceneIndex/resources/plugInfo.json"
echo "Moldavite scene index: $hydra/silicaSceneIndex.dylib"
