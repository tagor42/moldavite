#!/bin/zsh
# Undo install.zsh of a Moldavite binary release.
#
#   zsh uninstall.zsh
#
# Removes Moldavite.mod from your Maya 2027 preferences, but only when it points into this folder
# (a Moldavite.mod for another copy is kept). Nothing else is deleted: the links that install.zsh
# made inside cycles/ point at files of Maya and MayaUSD and are left alone, and so is this folder.
# Move the folder to the Trash yourself when you no longer need it.
#
# Environment: MAYA_APP_DIR (Maya preferences; default ~/Library/Preferences/Autodesk/maya).
set -euo pipefail

PKG_DIR="${0:A:h}"
PLUGIN_DIR="${PKG_DIR}/Moldavite"
MAYA_PREFS_ROOT="${MAYA_APP_DIR:-$HOME/Library/Preferences/Autodesk/maya}"
MOD_FILE="$MAYA_PREFS_ROOT/2027/modules/Moldavite.mod"

if [[ -f "$MOD_FILE" ]]; then
  mod_path="$(sed -n '1s/^+ MAYAVERSION:2027 [^ ]* [^ ]* //p' "$MOD_FILE")"
  if [[ -n "$mod_path" && "${mod_path:A}" == "${PLUGIN_DIR:A}" ]]; then
    rm -f -- "$MOD_FILE"
    echo "Removed $MOD_FILE"
  else
    echo "Kept $MOD_FILE (it points at '${mod_path:-unknown}', not at $PLUGIN_DIR)."
  fi
else
  echo "No Moldavite.mod found at $MOD_FILE."
fi

echo ""
echo "Restart Maya if it is open. To finish, move this folder to the Trash yourself:"
echo "  $PKG_DIR"
