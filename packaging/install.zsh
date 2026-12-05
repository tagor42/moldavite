#!/bin/zsh
# Moldavite binary release: user-level installer (no sudo).
#
#   zsh install.zsh [--mayahydra]
#
# Can be run from anywhere; it works on the folder this script is in. What it does:
#   1. checks Apple silicon, Maya 2027.3 and that MayaUSD has the USD version this release was built for;
#   2. removes the macOS quarantine attribute from this folder only;
#   3. links MayaUSD's USD libraries and Maya's Frameworks into cycles/ (needed by the final-frame renderer);
#   4. writes Moldavite.mod (Maya's module file) into your Maya preferences, pointing at this folder.
# --mayahydra additionally makes Maya use the patched MayaHydra shipped in mayahydra/ (optional).
#
# Environment: MAYA_LOCATION_DIR (default /Applications/Autodesk/maya2027), MAYAUSD_USD_DIR (the
# ".../mayausd/USD" folder of MayaUSD; default: the 0.38.0 folder next to Maya's), MAYA_APP_DIR
# (Maya preferences; default ~/Library/Preferences/Autodesk/maya).
set -euo pipefail
setopt extended_glob null_glob

PKG_DIR="${0:A:h}"
PLUGIN_DIR="$PKG_DIR/Moldavite"
CYCLES_ROOT="$PKG_DIR/cycles"
MAYAHYDRA_ROOT="$PKG_DIR/mayahydra"
MANIFEST="$PLUGIN_DIR/release-manifest.json"
MAYA_LOCATION="${MAYA_LOCATION_DIR:-/Applications/Autodesk/maya2027}"
MAYA_LOCATION="${MAYA_LOCATION%/}"
MAYA_PREFS_ROOT="${MAYA_APP_DIR:-$HOME/Library/Preferences/Autodesk/maya}"
MOD_FILE="$MAYA_PREFS_ROOT/2027/modules/Moldavite.mod"

die() { print -r -- "Error: $*" >&2; exit 1; }

use_mayahydra=0
for arg in "$@"; do
  case "$arg" in
    --mayahydra) use_mayahydra=1 ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$arg' (usage: zsh install.zsh [--mayahydra])" ;;
  esac
done

# --- The package itself -----------------------------------------------------------------------
[[ -f "$MANIFEST" && -f "$PLUGIN_DIR/install-maya-module.zsh" && -d "$CYCLES_ROOT/install-maya" ]] ||
  die "$PKG_DIR does not look like a Moldavite release (Moldavite/, cycles/install-maya/ or release-manifest.json is missing). Unpack the whole archive and run install.zsh from inside it."

# A top-level string value of a JSON file written with 2-space indentation (release-manifest.json,
# silica-mayahydra.json).
json_value() {
  local file=$1 key=$2 value=""
  if [[ -x /usr/bin/plutil ]]; then
    value="$(/usr/bin/plutil -extract "$key" raw -o - "$file" 2>/dev/null)" || value=""
  fi
  if [[ -z "$value" ]]; then
    value="$(sed -n "s/^ *\"$key\": *\"\([^\"]*\)\".*/\1/p" "$file" | head -n 1)"
  fi
  print -r -- "$value"
}
manifest_value() { json_value "$MANIFEST" "$1"; }
want_usd="$(manifest_value usd)"
want_maya="$(manifest_value maya)"
want_mayausd="$(manifest_value maya_usd)"
release="$(manifest_value release)"
[[ -n "$want_usd" && -n "$want_maya" && -n "$want_mayausd" ]] ||
  die "$MANIFEST lacks the usd, maya or maya_usd entries."
if (( use_mayahydra )) && [[ ! -f "$MAYAHYDRA_ROOT/silica-mayahydra.json" ]]; then
  die "--mayahydra was given but this release has no mayahydra/ folder (it was built without it)."
fi

# --- 1. The machine -----------------------------------------------------------------------------
[[ "$(/usr/bin/uname -s)" == Darwin ]] || die "Moldavite runs on macOS only."
if [[ "$(/usr/bin/uname -m)" != arm64 && "$(/usr/sbin/sysctl -in hw.optional.arm64 2>/dev/null || true)" != 1 ]]; then
  die "Moldavite needs a Mac with Apple silicon (arm64); this one is $(/usr/bin/uname -m)."
fi

MAYA_FRAMEWORKS="$MAYA_LOCATION/Maya.app/Contents/Frameworks"
if [[ ! -e "$MAYA_LOCATION/Maya.app/Contents/MacOS/Maya" || ! -d "$MAYA_FRAMEWORKS" ]]; then
  die "Maya was not found at $MAYA_LOCATION (no Maya.app/Contents/MacOS/Maya and Frameworks). Install Maya $want_maya, or set MAYA_LOCATION_DIR to its folder (for example /Applications/Autodesk/maya2027)."
fi
if [[ -f "$MAYA_LOCATION/cut-info.yaml" ]]; then
  maya_found="$(sed -n 's/^version:[[:space:]]*//p' "$MAYA_LOCATION/cut-info.yaml" | head -n 1)"
  if [[ -n "$maya_found" && "$maya_found" != "$want_maya" && "$maya_found" != "$want_maya".* ]]; then
    print -r -- "Warning: this release was built for Maya $want_maya, but $MAYA_LOCATION is Maya $maya_found. Moldavite is only tested with Maya $want_maya." >&2
  fi
fi

if [[ -n "${MAYAUSD_USD_DIR:-}" ]]; then
  USD_DIR="${MAYAUSD_USD_DIR%/}"
  [[ -d "$USD_DIR/lib" ]] || die "MAYAUSD_USD_DIR=$USD_DIR has no lib folder (it must be the MayaUSD '.../mayausd/USD' folder)."
else
  # Locate MayaUSD's USD folder next to Maya, case-insensitively (both mayausd and MayaUSD spellings exist).
  autodesk_dir="${MAYA_LOCATION:h}"
  usd_matches=( "$autodesk_dir"/(#i)mayausd/(#i)maya2027/${want_mayausd}_*/(#i)mayausd/(#i)usd(N/) )
  (( ${#usd_matches[@]} > 0 )) ||
    die "MayaUSD $want_mayausd was not found under $autodesk_dir/mayausd/maya2027/${want_mayausd}_*. This release needs the MayaUSD $want_mayausd that ships with Maya $want_maya; install or update Maya, or set MAYAUSD_USD_DIR to its '.../mayausd/USD' folder."
  USD_DIR="${usd_matches[-1]}"
  [[ -d "$USD_DIR/lib" ]] || die "$USD_DIR has no lib folder."
fi
USD_DIR="${USD_DIR:A}"
USD_LIB="$USD_DIR/lib"

# The USD version of that MayaUSD: pxr.h from its devkit archive (or an include folder).
pxr_text=""
if [[ -f "$USD_DIR/devkit.tgz" ]]; then
  pxr_text="$(/usr/bin/tar -xzOf "$USD_DIR/devkit.tgz" ./include/pxr/pxr.h 2>/dev/null)" ||
    pxr_text="$(/usr/bin/tar -xzOf "$USD_DIR/devkit.tgz" include/pxr/pxr.h 2>/dev/null)" || pxr_text=""
fi
if [[ -z "$pxr_text" && -f "$USD_DIR/include/pxr/pxr.h" ]]; then
  pxr_text="$(<"$USD_DIR/include/pxr/pxr.h")"
fi
have_usd="$(print -r -- "$pxr_text" | awk '/define PXR_MAJOR_VERSION/{a=$3} /define PXR_MINOR_VERSION/{b=$3} /define PXR_PATCH_VERSION/{c=$3} END{if (a != "" && b != "" && c != "") print a "." b "." c}')"
[[ -n "$have_usd" ]] ||
  die "Could not read the USD version of the MayaUSD at $USD_DIR (no devkit.tgz or include/pxr/pxr.h there)."
if [[ "$have_usd" != "$want_usd" ]]; then
  die "The MayaUSD at $USD_DIR has USD $have_usd, but this release was built for USD $want_usd (MayaUSD $want_mayausd). Moldavite would not load. Use a release built for your MayaUSD."
fi

if (( use_mayahydra )); then
  mh_usd_lib="$(json_value "$MAYAHYDRA_ROOT/silica-mayahydra.json" mayausd_lib)"
  if [[ -n "$mh_usd_lib" && "${mh_usd_lib:A}" != "$USD_LIB" ]]; then
    print -r -- "Warning: the bundled MayaHydra was built against $mh_usd_lib, but your MayaUSD is $USD_LIB. Moldavite will then leave Autodesk's MayaHydra in place." >&2
  fi
fi

# --- 2. Quarantine ------------------------------------------------------------------------------
# A browser download carries com.apple.quarantine, which makes macOS refuse the unsigned libraries Maya
# loads. Remove it from this folder only (before the links below are made; -s never follows a link).
/usr/bin/xattr -r -s -d com.apple.quarantine "$PKG_DIR" 2>/dev/null || true

# --- 3. MayaUSD and Maya links ------------------------------------------------------------------
# cycles/maya-usd-sdk/lib: MayaUSD's USD libraries for the final-frame renderer, without
# libOpenImageIO*.dylib (MayaUSD's OpenImageIO 2.5 must not shadow the 3.x one that Cycles ships).
SDK_DIR="$CYCLES_ROOT/maya-usd-sdk"
SDK_LIB="$SDK_DIR/lib"
[[ -L "$SDK_LIB" ]] && rm -f -- "$SDK_LIB"
[[ -e "$SDK_LIB" && ! -d "$SDK_LIB" ]] && die "$SDK_LIB exists and is not a folder."
mkdir -p "$SDK_LIB"
# Links from an earlier run (it may have used another MayaUSD); real files are left alone.
find "$SDK_LIB" -maxdepth 1 -type l -delete

for dylib in "$USD_LIB"/*.dylib; do
  base="${dylib:t}"
  [[ "$base" == libOpenImageIO*.dylib ]] && continue
  ln -sfn "$dylib" "$SDK_LIB/$base"
done
for sub in usd python; do
  [[ -e "$USD_LIB/$sub" ]] && ln -sfn "$USD_LIB/$sub" "$SDK_LIB/$sub"
done
for sub in plugin libraries resources; do
  [[ -e "$USD_DIR/$sub" ]] && ln -sfn "$USD_DIR/$sub" "$SDK_DIR/$sub"
done

# silica-cycles-render links @executable_path/../Frameworks/Python.framework/..., which resolves to
# cycles/Frameworks next to cycles/install-maya; its USD libraries come from cycles/maya-usd-sdk/lib
# (maya_scripts/cycles_render.py puts it on DYLD_LIBRARY_PATH for the renderer).
if [[ -e "$CYCLES_ROOT/Frameworks" && ! -L "$CYCLES_ROOT/Frameworks" ]]; then
  die "$CYCLES_ROOT/Frameworks exists and is not a link; move it away and run install.zsh again."
fi
ln -sfn "$MAYA_FRAMEWORKS" "$CYCLES_ROOT/Frameworks"

# --- 4. The Maya module -------------------------------------------------------------------------
if [[ -f "$MOD_FILE" ]]; then
  old_path="$(sed -n '1s/^+ MAYAVERSION:2027 [^ ]* [^ ]* //p' "$MOD_FILE")"
  if [[ -n "$old_path" && "${old_path:A}" != "${PLUGIN_DIR:A}" ]]; then
    print -r -- "Note: $MOD_FILE pointed at '$old_path'; it now points at this folder instead."
  fi
fi

env_args=( "SILICA_CYCLES_DIR=$CYCLES_ROOT" )
if (( use_mayahydra )); then
  env_args+=( "SILICA_MAYAHYDRA=1" "SILICA_MAYAHYDRA_DIR=$MAYAHYDRA_ROOT"
              "SILICA_MAYAPY=${SILICA_MAYAPY:-$MAYA_LOCATION/Maya.app/Contents/bin/mayapy}" )
else
  env_args+=( "SILICA_MAYAHYDRA=0" )
fi
/usr/bin/env "${env_args[@]}" /bin/zsh "$PLUGIN_DIR/install-maya-module.zsh"
[[ -f "$MOD_FILE" ]] || die "$MOD_FILE was not written."

# --- Done ---------------------------------------------------------------------------------------
echo ""
echo "Moldavite ${release:+($release) }is installed for Maya 2027."
echo "  - Quarantine attribute removed from: $PKG_DIR"
echo "  - MayaUSD $want_mayausd (USD $have_usd) libraries linked into: $SDK_LIB"
echo "  - Maya Frameworks linked at: $CYCLES_ROOT/Frameworks"
echo "  - Module file written: $MOD_FILE"
if (( use_mayahydra )); then
  echo "  - Patched MayaHydra: see the MayaHydra line above (it is used only when it matches your MayaUSD)"
fi
echo "Restart Maya; Moldavite loads with it (renderer entry and a Moldavite menu)."
echo ""
echo "To undo: zsh \"$PKG_DIR/uninstall.zsh\" (removes Moldavite.mod), then move this folder to the Trash."
echo "If you move this folder, run install.zsh again from its new place."
