# Installing Moldavite (binary release)

Moldavite renders Autodesk Maya scenes, and the Maya viewport, with Cycles. This archive contains
the plug-in and its prebuilt libraries; you do not build anything. Status: experimental.

## Requirements

- A Mac with Apple silicon (M1 or newer), macOS.
- Autodesk Maya 2027.3 with the MayaUSD plug-in that ships with it (MayaUSD 0.38.0), installed in
  `/Applications/Autodesk/maya2027`. Maya, Arnold and MayaUSD are not part of this archive.
- The install script checks that your MayaUSD uses the same USD version as this release (see
  `Moldavite/release-manifest.json`) and stops with a message when it does not.

## Install

1. Unpack the archive anywhere you like (your home folder, `~/Applications`, ...) and keep the
   unpacked folder where it is: Maya loads Moldavite from there. If you move the folder later,
   run `install.zsh` again from its new place.
2. Open Terminal and run, from anywhere:

       zsh /path/to/Moldavite-<version>-maya2027.3-macos-arm64/install.zsh

   (or `cd` into the folder and run `zsh install.zsh`). No `sudo` is needed. Add `--mayahydra`
   to also use the patched MayaHydra viewport that is shipped in `mayahydra/` (optional; it is
   used only when your MayaUSD is the one it was built against).
3. Restart Maya. Moldavite loads with Maya: a Moldavite entry appears in the renderer list of
   the Render Settings and a Moldavite menu in the menu bar.

If Maya is installed somewhere else, set `MAYA_LOCATION_DIR` (for example
`MAYA_LOCATION_DIR=/Applications/Autodesk/maya2027 zsh install.zsh`); `MAYAUSD_USD_DIR` points at
MayaUSD's `.../mayausd/USD` folder when it is not next to Maya.

## What the install script does

- Removes the macOS quarantine attribute (`com.apple.quarantine`) from this folder only, with
  `xattr`. A file that comes from a browser download is quarantined, and macOS then refuses to
  load the unsigned libraries that Maya needs here. Nothing outside this folder is touched.
- Creates links inside `cycles/`: `cycles/maya-usd-sdk/lib` to MayaUSD's USD libraries (without its
  OpenImageIO) and `cycles/Frameworks` to Maya's Frameworks. The final-frame renderer needs both.
  Running the script again refreshes them.
- Writes `Moldavite.mod` into your Maya preferences
  (`~/Library/Preferences/Autodesk/maya/2027/modules/`, or `$MAYA_APP_DIR/2027/modules/`), pointing
  at this folder. A `Moldavite.mod` that pointed at another copy is replaced.

## Uninstall

    zsh uninstall.zsh

removes `Moldavite.mod` (only when it points into this folder). Then move the folder to the Trash
yourself. The links made inside `cycles/` only point at files of Maya and MayaUSD, which stay
untouched.

## Notes

- Rendering uses the GPU through Metal. To use the CPU, edit the `CYCLES_DEVICE = METAL` line in
  `Moldavite.mod`.
- The libraries are ad-hoc signed, not notarized. If Maya reports a library it cannot load after a
  fresh download, run `install.zsh` again (it clears the quarantine attribute).
- Licences: `Moldavite/LICENSE` (Apache-2.0), `Moldavite/NOTICE`, and `licenses/` with the notices
  of the bundled third-party libraries (`licenses/THIRD_PARTY_NOTICES.md`).
- Source code, build scripts and issue tracker: the Moldavite repository this release was built from.
