#!/bin/zsh
# Launch Maya 2027.3 with Moldavite and the Cycles Hydra delegate.
# Usage: zsh launch-maya-silica.zsh [--] [Maya arguments]
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
MAYA_BIN="${SILICA_MAYA_BIN:-/Applications/Autodesk/maya2027/Maya.app/Contents/MacOS/Maya}"
CYCLES_DIR="${SILICA_CYCLES_DIR:-$HOME/silica-build/cycles}"
CYCLES_DIR="${CYCLES_DIR:A}"
CYCLES_INSTALL="$CYCLES_DIR/install-maya"
CYCLES_HYDRA="$CYCLES_INSTALL/hydra"

if [[ ! -f "$CYCLES_HYDRA/hdCycles.dylib" || ! -d "$CYCLES_INSTALL/lib" ||
      ( ! -x "$CYCLES_INSTALL/silica-cycles-render" && ! -x "$CYCLES_INSTALL/omr-cycles-render" ) ]]; then
  echo "Error: no complete Cycles build in $CYCLES_INSTALL. Build it with spike/cycles/build-cycles-maya.zsh or set SILICA_CYCLES_DIR." >&2
  exit 1
fi
if [[ ! -f "$CYCLES_HYDRA/mayaUsdPlugInfo.json" ]]; then
  echo "Error: $CYCLES_HYDRA/mayaUsdPlugInfo.json is missing. Run install-maya-module.zsh for this Cycles build first." >&2
  exit 1
fi
if [[ ! -x "$MAYA_BIN" ]]; then
  echo "Error: Maya 2027 not found at $MAYA_BIN." >&2
  exit 1
fi

export SILICA_CYCLES_DIR="$CYCLES_DIR"
export MAYA_PXR_PLUGINPATH_NAME="${MAYA_PXR_PLUGINPATH_NAME:+$MAYA_PXR_PLUGINPATH_NAME:}$CYCLES_HYDRA"
export CYCLES_DEVICE="${CYCLES_DEVICE:-METAL}"
export MAYA_DISABLE_CIP=1
export MAYA_DISABLE_CER=1
export PYTHONPATH="$SCRIPT_DIR/maya_scripts${PYTHONPATH:+:$PYTHONPATH}"
export MAYA_SCRIPT_PATH="${MAYA_SCRIPT_PATH:+$MAYA_SCRIPT_PATH:}$SCRIPT_DIR/maya_scripts"
export MAYA_RENDER_DESC_PATH="${MAYA_RENDER_DESC_PATH:+$MAYA_RENDER_DESC_PATH:}$SCRIPT_DIR/rendererDesc"

if [[ "${1:-}" == -- ]]; then
  shift
fi
echo "Launching Moldavite with Maya 2027.3 and Cycles ($CYCLES_DEVICE): $CYCLES_DIR"
exec "$MAYA_BIN" "$@"
