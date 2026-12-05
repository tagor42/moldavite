# Moldavite

Moldavite (formerly Silica) is a Maya 2027 plug-in that renders Maya scenes, and the Maya viewport, with
[Cycles](https://www.cycles-render.com/). It translates the scene (geometry, lights, shaders
including Arnold/MtoA and legacy Maya shaders, volumes, hair, particles, instancing, motion blur)
to USD and renders it with a patched Cycles build. The same engine drives the live viewport
(through MayaHydra) and the final-frame render and batch queue.

Status: experimental. Developed and tested on macOS with Apple silicon and Maya 2027.3, rendering
on the GPU through Metal (CPU also works). Other platforms are not supported. Arnold is used as the
reference for look and behaviour; known differences are noted in code comments and tests.

Internal names keep the `silica` prefix (Python modules `silica_*.py`, Maya node types such as `silicaGlobals`, the renderer key `silica`, `SILICA_*` environment variables), so scenes and scripts stay compatible with the project's earlier name. The same goes for the Cycles and MayaHydra patch files, the cache folder `~/Library/Caches/Silica` and the patched MayaHydra's `SilicaDeform` names.

## What is in this repository

- `maya_scripts/` - the Maya plug-in (Python): scene translation, render view, render settings UI,
  batch/sequence/playblast, AOVs, denoising, library, diagnostics, `userSetup.py`.
- `silica-render-queue.py` - command-line batch/serve front end.
- `hydra/` - Moldavite's Hydra scene index (C++), which feeds Moldavite's light values to MayaHydra.
- `native/` - small native helpers (OpenVDB writer for Maya Fluids, MetalFX upscaler).
- `rendererDesc/silicaRenderer.xml` - registers the renderer with Maya's Render Settings.
- `spike/cycles/` - build script and patches for Cycles (hdCycles viewport patch, final-frame
  driver patch) and for OpenImageIO.
- `spike/mayahydra/` - build script and patch for Autodesk's MayaHydra (notes there are mostly in Turkish).
- `package-release.py`, `packaging/` - stages, checks and archives a binary release (see below) and holds its `install.zsh`, `uninstall.zsh` and `INSTALL.md`.
- `tests/` - unit tests (pure Python, no Maya needed) and Maya/GUI test harnesses.
- `licenses/`, `THIRD_PARTY_NOTICES.md`, `NOTICE`, `LICENSE` - Apache-2.0 plus third-party notices.

## Requirements

- macOS on Apple silicon, Autodesk Maya 2027.3 (and the MayaUSD plug-in that ships with it).
  Maya, Arnold/MtoA and MayaUSD are not included and not redistributed.
- To build: Xcode command line tools, CMake, Ninja, git and git-lfs (Blender's precompiled macOS
  libraries, about 2.4 GB), and the Maya 2027.3 Devkit for the MayaHydra build (not downloaded
  by the scripts; see `spike/mayahydra/build-mayahydra.zsh`).
- To run the unit tests: Python 3 (standard library only).

## Build

Everything builds into `~/silica-build/` by default; set `SILICA_CYCLES_DIR` (and
`SILICA_MAYAHYDRA_DIR`) to use another place. Paths to Maya and MayaUSD can be overridden with
`MAYA_LOCATION_DIR`, `MAYAUSD_USD_DIR` and `MAYAUSD_DIR`.

1. Cycles with Moldavite's patches, the Hydra delegate, the final-frame driver, Moldavite's scene index
   and the OpenVDB writer:

       zsh spike/cycles/build-cycles-maya.zsh [WORK_DIR]     # default ~/silica-build/cycles

   The script clones Cycles at a pinned commit, applies `hdcycles-viewport.patch` and
   `cycles-final-driver.patch`, rebuilds OpenImageIO without HEIF/AVIF (`build-oiio-noheif.zsh`),
   builds against MayaUSD's own USD, then runs `hydra/build-silica-hydra.zsh` (the scene index) and
   `build-vdb-write.zsh`. Results: `install-maya/hydra/hdCycles.dylib`, `install-maya/silica-cycles-render`.
2. Optional MetalFX upscaler: `zsh build-metalfx-upscale.zsh`.

## Scene index and MayaHydra

Maya's viewport draws through MayaHydra. Moldavite's scene index (`hydra/silica_scene_index.cpp`) is
loaded by the Hydra plug-in path set in the module file and adjusts light values and related
scene data so the Cycles viewport matches the final frame. Autodesk's stock MayaHydra 0.8.3 can
crash with some delegates (for example on light icons and when a viewport leaves Cycles); Moldavite
therefore also carries `spike/mayahydra/mayahydra-silica.patch`. Building it is optional:

    zsh spike/mayahydra/build-mayahydra.zsh [WORK_DIR]       # default ~/silica-build/mayahydra

See `spike/mayahydra/README.md` for what the patch changes and how the build replaces Autodesk's
copy inside Maya (opt-in with `SILICA_MAYAHYDRA=1` when running the installer).

## Install the Maya module

    zsh install-maya-module.zsh

writes `Moldavite.mod` into `$MAYA_APP_DIR` (default `~/Library/Preferences/Autodesk/maya/2027/modules`),
pointing at this checkout, the Cycles build (`SILICA_CYCLES_DIR`) and the Hydra plug-in path.
Restart Maya; Moldavite then loads with Maya (renderer entry and a Moldavite menu).
`zsh launch-maya-silica.zsh` starts Maya with the same environment without installing anything.
`CYCLES_DEVICE=METAL` is written to the module; edit that line for CPU rendering.

## Binary releases

Testers do not have to build anything. A release is one archive,
`Moldavite-<version>-maya2027.3-macos-arm64.tar.gz`, with a `.sha256` file next to it:

1. Download and unpack it anywhere, and keep the unpacked folder where it is.
2. Run `zsh install.zsh` from inside the folder (no `sudo`; add `--mayahydra` for the optional patched
   MayaHydra). It checks your Maya and MayaUSD, removes the macOS quarantine attribute from that folder
   only (browser downloads are quarantined and macOS would refuse to load the unsigned libraries),
   links MayaUSD's USD libraries and Maya's Frameworks into the folder's `cycles/` and writes
   `Moldavite.mod`. Then restart Maya. `zsh uninstall.zsh` removes the module file again; move the folder to the
   Trash yourself.
3. Requirements: a Mac with Apple silicon, Maya 2027.3 with its MayaUSD 0.38.0 (the script stops when
   the USD version differs from the one the release was built for). Maya, Arnold and MayaUSD are not included.
   Experimental software; see Known limits. `INSTALL.md` in the archive says the same.

To build a release (maintainers): build Cycles (`spike/cycles/build-cycles-maya.zsh`), the optional MetalFX
upscaler (`build-metalfx-upscale.zsh`) and, if wanted, MayaHydra (`spike/mayahydra/build-mayahydra.zsh`),
(set `CFLAGS` and `CXXFLAGS` to `-ffile-prefix-map=<work folder>=/moldavite-build` when building,
so the source paths compiled into the binaries do not name your home folder), then

    python3 package-release.py ~/Moldavite-1.0-maya2027.3-macos-arm64 \
        --cycles-dir ~/silica-build/cycles --mayahydra-dir ~/silica-build/mayahydra/install \
        --version 1.0 --archive ~/Moldavite-1.0-maya2027.3-macos-arm64.tar.gz \
        --forbid ~/forbidden-strings.txt

The tool copies the plug-in, the Cycles install and the MayaHydra install into a new folder, rewrites the
Mach-O load commands to relative paths (the MayaHydra install keeps its absolute MayaUSD and Maya paths on
purpose), re-signs them ad hoc, gathers the licence files, writes `Moldavite/release-manifest.json`, then
verifies the result (no developer paths, valid signatures, no HEIF/AVIF codec code in OpenImageIO, plugInfo
USD version, manifest file list). `--forbid FILE` names a text file, kept outside the repository, with one
substring per line that must not occur in any staged file, text or binary; the tool reports file and string
and fails otherwise. `--no-mayahydra` stages a release without MayaHydra. `python3 package-release.py --verify DIR`
re-checks a stage. The `.tar.gz` always unpacks to a folder named `Moldavite-<version>-maya2027.3-macos-arm64`.

## Run the tests

    python3 -m unittest discover -s tests -p "test_*.py"

These unit tests run against a fake `maya.cmds` and need neither Maya nor a built Cycles
(some skip when an optional tool such as `oiiotool` is missing). `run-all-tests.zsh` additionally
runs the live Maya tests (`tests/verify_*.py`) with `mayapy`; those need Maya 2027.3 and the Cycles
build. They run four `mayapy` processes at a time, the longest first (`SILICA_SUITE_JOBS=1` runs
them one by one); each writes its own log, a failure prints its log after the others have run, and
`SILICA_SUITE_FAIL_FAST=1` starts no new test after the first failure. On a 36 GB M4 Max the suite
takes about six minutes; six at once sometimes ran out of Metal memory. Tests that need private
or third-party scenes read them from `$SILICA_TEST_ASSETS`
(`tests/scoreboard.py` with `tests/bench/shots.json`, `tests/verify_viewport_volumes.py`) and
are not runnable without your own assets. `tests/gui_cycles_viewport.py` with
`tests/run-cycles-viewport-gui.zsh` is the GUI viewport harness (needs a GUI Maya session).

## Known limits

- Apple silicon macOS and Maya 2027.3 only; the Cycles and MayaHydra builds are pinned to the
  versions named in the build scripts.
- Final-frame support follows what Cycles supports; Arnold-only features are translated where a
  measured equivalent exists and otherwise reported as warnings. Differences from Arnold are
  expected in places (see the comments and tests).
- The MayaHydra patch is a fork-level change to Autodesk's code and has to be rebuilt for each
  MayaUSD/MayaHydra version.
- Some comments, notes and UI strings are in Turkish; the plug-in UI is bilingual.
- Binary releases are experimental and ad-hoc signed (not notarized); they are built for one MayaUSD/USD version (see Binary releases).

## License

Apache License 2.0, see `LICENSE`. Copyright 2026 The Moldavite Authors. Patches to Cycles and
MayaHydra keep their original Apache-2.0 notices; see `NOTICE` and `THIRD_PARTY_NOTICES.md`.
