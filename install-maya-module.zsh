#!/bin/zsh
# Maya 2027 normal acildiginda (Dock / Applications) Moldavite'i otomatik yukleyen .mod kurucusu.
set -euo pipefail

PROJ_DIR="${0:A:h}"
MAYA_PREFS_ROOT="${MAYA_APP_DIR:-$HOME/Library/Preferences/Autodesk/maya}"
MOD_DIR="$MAYA_PREFS_ROOT/2027/modules"
MOD_FILE="$MOD_DIR/Moldavite.mod"

mkdir -p "$MOD_DIR"

# Cycles (the core engine): the build's Hydra delegate for the live viewport. MayaHydra finds it
# through MAYA_PXR_PLUGINPATH_NAME and a mayaUsdPlugInfo.json in the hydra folder, whose version
# check keeps a MayaUSD with another USD from loading this build; CYCLES_DEVICE=METAL renders on
# the GPU (hdCycles uses the CPU otherwise). A module cannot set a variable only when it is unset,
# so this overrides CYCLES_DEVICE from the shell: edit the line in Moldavite.mod for the CPU.
CYCLES_DIR="${SILICA_CYCLES_DIR:-$HOME/silica-build/cycles}"
CYCLES_DIR="${CYCLES_DIR:A}"
CYCLES_HYDRA="$CYCLES_DIR/install-maya/hydra"
CYCLES_LINES=""
if [[ -f "$CYCLES_HYDRA/hdCycles.dylib" ]]; then
  pxr_h="$CYCLES_DIR/maya-usd-sdk/include/pxr/pxr.h"
  plug_info="$CYCLES_HYDRA/mayaUsdPlugInfo.json"
  usd_version=""
  usd_from_plug_info=0
  if [[ -f "$pxr_h" ]]; then
    usd_version="$(awk '/define PXR_MAJOR_VERSION/{a=$3} /define PXR_MINOR_VERSION/{b=$3} /define PXR_PATCH_VERSION/{c=$3} END{if (a != "") print a "." b "." c}' "$pxr_h")"
  elif [[ -f "$plug_info" ]]; then
    # Packaged installs do not ship maya-usd-sdk headers and are root-owned: read the USD
    # version from the staged mayaUsdPlugInfo.json without attempting to rewrite it.
    usd_version="$(sed -n 's/.*"USD"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$plug_info" | head -n 1)"
    [[ -n "$usd_version" ]] && usd_from_plug_info=1
  fi
  if [[ -z "$usd_version" ]]; then
    echo "UYARI: Cycles build'inin USD surumu okunamadi ($pxr_h veya $plug_info); viewport icin Cycles eklenmedi." >&2
  else
    if (( usd_from_plug_info == 0 )); then
      plug_text="{\"MayaUsdIncludes\": [{\"PlugPath\": \".\", \"VersionCheck\": {\"Python\": \"3\", \"USD\": \"$usd_version\"}}]}"
      # A build folder this user cannot write (e.g. a package installed for another account) keeps its file.
      if [[ "$(cat "$plug_info" 2>/dev/null)" != "$plug_text" ]] && ! print -r -- "$plug_text" 2>/dev/null > "$plug_info"; then
        echo "UYARI: $plug_info yazilamadi; MayaUSD Cycles viewport'unu bu surum denetimi olmadan yuklemez." >&2
      fi
    fi
    # Absolute paths: "=" and "+=" (":=" and "+:=" make a path relative to the module folder).
    CYCLES_LINES="SILICA_CYCLES_DIR = $CYCLES_DIR
MAYA_PXR_PLUGINPATH_NAME += $CYCLES_HYDRA
CYCLES_DEVICE = METAL"
  fi
else
  echo "UYARI: Cycles build bulunamadi ($CYCLES_HYDRA/hdCycles.dylib); Moldavite, Cycles derlenene kadar render alamaz." >&2
  echo "       spike/cycles/build-cycles-maya.zsh ile derleyin ya da SILICA_CYCLES_DIR verin, sonra bu betigi yeniden calistirin." >&2
fi

# Moldavite's MayaHydra (spike/mayahydra, option A+): a MAYAHYDRA section in Moldavite.mod replaces
# MayaUSD's MayaHydra with our build, written only when Maya's active MayaUSD is the one the build
# was made for (its silica-mayahydra.json). Maya is asked which MayaUSD it runs (mayapy with these
# preferences, without userSetup.py). Opt-in for now (SILICA_MAYAHYDRA=1): the user's own Maya
# switches only when they decide; without it Autodesk's MayaHydra stays. SILICA_MAYAHYDRA_DIR picks
# the build (default ~/silica-build/mayahydra/install). At every start Moldavite removes the section again when
# MayaUSD changes (silica_mayahydra.startup_check).
MAYAHYDRA_LINES=""
MAYAPY="${SILICA_MAYAPY:-/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy}"
if [[ "${SILICA_MAYAHYDRA:-0}" != 1 ]]; then
  echo "MayaHydra: Autodesk'in MayaHydra'si kaliyor (Moldavite'nin derlemesi icin SILICA_MAYAHYDRA=1)."
elif [[ -x "$MAYAPY" ]]; then
  mh_err="$(mktemp)"
  MAYAHYDRA_LINES="$(cd "${TMPDIR:-/tmp}" && env MAYA_APP_DIR="$MAYA_PREFS_ROOT" MAYA_SKIP_USERSETUP_PY=1 \
    "$MAYAPY" -I "$PROJ_DIR/maya_scripts/silica_mayahydra.py" section 2> "$mh_err")" || MAYAHYDRA_LINES=""
  echo "MayaHydra: $(sed -n 's/^SILICA_MAYAHYDRA_REASON //p' "$mh_err" | tail -1)"
  rm -f -- "$mh_err"
fi

MOD_TEMP="$(mktemp "$MOD_DIR/.Silica.XXXXXX")"
trap 'rm -f -- "$MOD_TEMP"' EXIT
cat <<EOF > "$MOD_TEMP"
+ MAYAVERSION:2027 Moldavite 1.0 $PROJ_DIR
scripts: maya_scripts
PYTHONPATH +:= maya_scripts
MAYA_RENDER_DESC_PATH +:= rendererDesc
EOF
[[ -n "$CYCLES_LINES" ]] && print -r -- "$CYCLES_LINES" >> "$MOD_TEMP"
[[ -n "$MAYAHYDRA_LINES" ]] && print -r -- "$MAYAHYDRA_LINES" >> "$MOD_TEMP"

mv -f -- "$MOD_TEMP" "$MOD_FILE"
# The plugin was called OpenMoonRay before 21 Nov 2026: a module file for this copy (or for a
# folder that no longer exists) would load it a second time. One for another copy is left alone.
OLD_MOD="$MOD_DIR/OpenMoonRay.mod"
if [[ -f "$OLD_MOD" ]]; then
  old_path="$(sed -n '1s/^+ MAYAVERSION:2027 OpenMoonRay 1.0 //p' "$OLD_MOD")"
  if [[ -z "$old_path" || ! -d "$old_path" || "$old_path" == "$PROJ_DIR" || "$old_path" == "${PROJ_DIR:h}/OpenMoonRay-Maya" ]]; then
    rm -f -- "$OLD_MOD"
    echo "Eski modul kaldirildi: $OLD_MOD"
  else
    echo "UYARI: $OLD_MOD baska bir kopyayi yukluyor ($old_path); Maya eklentiyi iki kez yukler. Gerekmiyorsa silin." >&2
  fi
fi
# The plug-in was called Silica before it was renamed Moldavite: a Silica.mod for this copy (or for a  # rename_display: keep
# folder that no longer exists) would load it a second time. One for another copy is left alone.
OLD_SILICA_MOD="$MOD_DIR/Silica.mod"  # rename_display: keep
if [[ -f "$OLD_SILICA_MOD" ]]; then  # rename_display: keep
  old_silica_path="$(sed -n '1s/^+ MAYAVERSION:2027 Silica 1.0 //p' "$OLD_SILICA_MOD")"  # rename_display: keep
  if [[ -z "$old_silica_path" || ! -d "$old_silica_path" || "$old_silica_path" == "$PROJ_DIR" ]]; then
    rm -f -- "$OLD_SILICA_MOD"
    echo "Eski modul kaldirildi: $OLD_SILICA_MOD"
  else
    echo "UYARI: $OLD_SILICA_MOD baska bir kopyayi yukluyor ($old_silica_path); Maya eklentiyi iki kez yukler. Gerekmiyorsa silin." >&2
  fi
fi
echo "Kuruldu: $MOD_FILE"
cat "$MOD_FILE"
