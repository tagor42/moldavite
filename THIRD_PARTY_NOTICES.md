# Third-Party Notices and Bundled Component Inventory

This document lists the third-party components bundled in the **Moldavite for Maya 2027 (Apple Silicon / arm64)** macOS package (`/Applications/Silica/Maya2027/`) and the host dependencies it expects. Licence files collected at staging time are installed under `/Applications/Silica/Maya2027/licenses/`, and `release-manifest.json` records the exact versions, build date, and file list.

> This repository is source only: it ships no packaged build, and the packaging script named below is not part of it. The list documents what a packaged build of Moldavite contains and must carry.

Statuses describe the current build. **Verified** rows were checked against the shipped binaries (symbols, dependencies, version strings) and the sources. **Upstream notice file to add at release** rows have an identified licence but still need the exact upstream notice file. Copyright lines come from Blender's licence register (`release/license/license.md`) for the matching version, or from the component's own source headers. Licence texts not supplied by `licenses/cycles/` are in `licenses/third-party/`, with a copyright table in `licenses/third-party/COPYRIGHTS.md`.

## 1. Core Bundled Components

| Component | Exact version / commit | Shipped files or embedding binary | SPDX licence | Copyright / attribution | Status |
| --- | --- | --- | --- | --- | --- |
| **Cycles** | 6ea3d9bcd81a24e880f3b0cb71863cc8077c3288 | `cycles/install-maya/silica-cycles-render`, `cycles`, `hydra/hdCycles.dylib`, `source/` | Apache-2.0; file-level BSD-3-Clause and MIT | Copyright 2011-2022 Blender Foundation; Copyright 2022-present Blender Authors (per-file SPDX headers) | Verified. Moldavite patches: `hdcycles-viewport.patch`, `cycles-final-driver.patch`. The GPL-noticed `third_party/atomic` headers are not compiled: Moldavite's patch replaces them with C++20 `std::atomic_ref` / `std::atomic` (Blender main's November 2026 change) and removes their include path, so any use fails to build. Staged Metal sources keep their file headers; `licenses/cycles/` supplies Apache-2.0, BSD-3-Clause, MIT and Zlib. |
| **Autodesk MayaHydra & Flow Viewport (Moldavite fork)** | 0.8.3 (422d08ae76904a878078958f5ea4f07f6da1be5f) | `mayahydra/lib/maya/mayaHydra.bundle`, `libmayaHydraLib.dylib`, `libflowViewport.dylib`, `libufeExtensions.dylib`, `scripts/`, `renderDesc/` | Apache-2.0 | Copyright Autodesk, Inc. (per-file headers) | Verified; `licenses/mayahydra/maya-hydra-LICENSE.md`. Modified by Moldavite: `mayahydra-silica.patch`, recorded in `mayahydra/silica-mayahydra.json`. |
| **Hydra Viewport Toolbox (HVT)** | 0.26.05 | `mayahydra/lib/libhvt.0.26.05.dylib`, `libhvt.dylib`, `include/hvt/resources/` | Apache-2.0; Pixar-derived shaders: TOST-1.0 | Copyright 2025-2026 Autodesk, Inc. (per-file headers) | Verified; Pixar-derived `.glslfx` shaders use the OpenUSD TOST-1.0 licence; full text staged here. |
| **HVT Pixar-derived `.glslfx` shaders** | HVT 0.26.05 (shader revision not separately identified) | `mayahydra/include/hvt/resources/` | TOST-1.0 | Universal Scene Description Copyright 2016 Pixar All rights reserved. This product includes software developed at: Pixar (http://www.pixar.com/). | Verified; The register’s USD attribution covers the Pixar-derived shader provenance; the OpenUSD version in the register is 26.08, while the host USD version is 0.25.11. |

Moldavite Scene Index (`cycles/install-maya/hydra/silicaSceneIndex.dylib` and `resources/plugInfo.json`) and the optional Moldavite MetalFX Spatial Upscale Helper (`bin/silica-metalfx-upscale`) are local Moldavite proprietary components, not third-party register entries.

## 2. Bundled Shared Libraries and CLI Tools (`cycles/install-maya/lib/` and `bin/`)

Blender's prebuilt `lib/macos_arm64` tree supplies these libraries. The status column distinguishes release blockers from upstream notice packets still needed.

| Component | Exact version / commit | Shipped files or embedding binary | SPDX licence | Copyright / attribution | Status |
| --- | --- | --- | --- | --- | --- |
| **OpenImageIO** | 3.1.16.0, rebuilt by Moldavite without HEIF/AVIF | `lib/libOpenImageIO.dylib`, `lib/libOpenImageIO_Util.dylib`, `bin/oiiotool`, `bin/maketx` | Apache-2.0 | Copyright Contributors to the OpenImageIO project. | Verified. Built by `spike/cycles/build-oiio-noheif.zsh` with Blender's recipe and patches but `USE_LIBHEIF=OFF`: no libheif or libaom code (0 `_heif_`/`_aom_codec_` symbols; `package-release.py --verify` checks this). Upstream third-party notices: `licenses/third-party/OpenImageIO-3.1.16.0-THIRD-PARTY.md`. |
| **OpenEXR / Iex / IlmThread** | 3.4.10 | `lib/libOpenEXR.dylib`, `lib/libOpenEXRCore.dylib`, `lib/libOpenEXRUtil.dylib`, `lib/libIex.dylib`, `lib/libIlmThread.dylib` | BSD-3-Clause | Copyright Contributors to the OpenEXR Project. All rights reserved. | Verified |
| **Imath** | 3.2.2 | `lib/libImath.dylib` | BSD-3-Clause | Copyright Contributors to the OpenEXR Project. All rights reserved. | Verified |
| **OpenColorIO** | 2.5.0 | `lib/libOpenColorIO.dylib` | BSD-3-Clause | Copyright Contributors to the OpenColorIO Project. | Verified |
| **Intel Open Image Denoise (OIDN)** | 2.5.0 | `lib/libOpenImageDenoise.dylib`, `lib/libOpenImageDenoise_core.dylib`, `lib/libOpenImageDenoise_device_cpu.dylib`, `lib/libOpenImageDenoise_device_metal.dylib` | Apache-2.0 | Copyright 2018-2026 Intel Corporation | Upstream notice file to add at release (third-party-programs*.txt and model-weights licence) |
| **Intel Embree** | 4.4.1 | `lib/libembree4.dylib` | Apache-2.0 | Copyright 2009-2024 Intel Corporation | Upstream notice file to add at release (third-party notices) |
| **OpenVDB** | 13.0.0 | `lib/libopenvdb.dylib` | Apache-2.0; embedded OpenEXR `math/Half.h`: BSD-3-Clause | Copyright Contributors to the OpenVDB Project | Verified; Blender’s register files OpenVDB under MPL-2.0, but 160 OpenVDB headers identify Apache-2.0; this release uses Apache-2.0. |
| **OpenJPH** | 0.25.2 | `lib/libopenjph.dylib` | BSD-2-Clause | Copyright (c) 2019, Aous Naman Copyright (c) 2019, Kakadu Software Pty Ltd, Australia Copyright (c) 2019, The University of New South Wales, Australia | Verified |
| **oneTBB** | 2022.3.0 | `lib/libtbb.dylib`, `lib/libtbbmalloc.dylib`, `lib/libtbbmalloc_proxy.dylib` | Apache-2.0 | Copyright (c) 2005-2020 Intel Corporation | Upstream notice file to add at release (third-party notices) |

## 3. Statically Linked / Header-Embedded Third-Party Libraries

The binaries and shared libraries embed these components.

| Component | Exact version / commit | Shipped files or embedding binary | SPDX licence | Copyright / attribution | Status |
| --- | --- | --- | --- | --- | --- |
| **SSE2NEON** | 227cc413fb2d50b2a10073087be96b59d5364aea | `silica-cycles-render`, `cycles`, `hdCycles.dylib` | MIT | Copyright sse2neon contributors | Verified |
| **Zstandard (zstd)** | 1.5.7 | `silica-cycles-render`, `cycles` (105 symbols) | BSD-3-Clause (chosen branch of dual licence) | Copyright (c) 2016-present, Facebook, Inc. All rights reserved. | Verified |
| **pugixml** | 1.10 | `cycles`, `libOpenImageIO.dylib` | MIT | Copyright (c) 2006-2020 Arseny Kapoulkine | Verified |
| **fmt** | 12.1.0 | `libOpenImageIO.dylib`, `libOpenImageIO_Util.dylib` | MIT | Copyright (c) 2012 - present, Victor Zverovich and {fmt} contributors | Verified |
| **libpng** | 1.6.58 | `libOpenImageIO.dylib` | libpng-2.0 | Copyright (c) 1995-2026 The PNG Reference Library Authors. Copyright (c) 2018-2026 Cosmin Truta. Copyright (c) 2000-2002, 2004, 2006-2018 Glenn Randers-Pehrson. Copyright (c) 1996-1997 Andreas Dilger. Copyright (c) 1995-1996 Guy Eric Schalnat, Group 42, Inc. | Verified |
| **OpenJPEG** | 2.5.3 | `libOpenImageIO.dylib` | BSD-2-Clause | Copyright (c) 2002-2014, Universite catholique de Louvain (UCL), Belgium. Copyright (c) 2002-2014, Professor Benoit Macq. Copyright (c) 2003-2014, Antonin Descampe. Copyright (c) 2003-2009, Francois-Olivier Devaux. Copyright (c) 2005, Herve Drolon, FreeImage Team. Copyright (c) 2002-2003, Yannick Verschueren. Copyright (c) 2001-2003, David Janssens. Copyright (c) 2011-2012, Centre National d'Etudes Spatiales (CNES), France. Copyright (c) 2012, CS Systemes d'Information, France. | Verified |
| **libjpeg-turbo** | 2.1.3 | `libOpenImageIO.dylib` | BSD-3-Clause (register; upstream packet also required) | Copyright (C)2009-2020 D. R. Commander. All Rights Reserved. Copyright (C)2015 Viktor Szathmáry. All Rights Reserved. | Upstream notice file to add at release (LICENSE.md and README.ijg) |
| **libwebp / SharpYUV** | 1.6.0 | `libOpenImageIO.dylib` | BSD-3-Clause (register; upstream packet also required) | Copyright (c) 2010, Google Inc. All rights reserved. | Upstream notice file to add at release (COPYING and PATENTS) |
| **libtiff** | 4.7.1 (built by Moldavite, without libdeflate) | `libOpenImageIO.dylib` | libtiff | Copyright © 1988-1997 Sam Leffler. Copyright © 1991-1997 Silicon Graphics, Inc. | Verified; `licenses/third-party/libtiff-4.7.1-LICENSE.md`. |
| **robin-map** | 1.3.0 | `libOpenImageIO.dylib` (header-only, instantiated in OIIO) | MIT | Copyright (c) 2017 Thibaut Goetghebuer-Planchon <tessil@gmx.com> | Verified; `licenses/third-party/robin-map-1.3.0-LICENSE`. |
| **libdeflate** | 1.18 | `libOpenEXRCore.dylib` | MIT | Copyright 2016 Eric Biggers | Verified |
| **Expat** | 2.7.5 | `libOpenColorIO.dylib` (version string) | MIT | Copyright (c) 1998-2000 Thai Open Source Software Center Ltd and Clark Cooper. Copyright (c) 2001-2025 Expat maintainers. | Verified |
| **yaml-cpp** | 0.8.0 | `libOpenColorIO.dylib` | MIT | Copyright (c) 2008-2015 Jesse Beder | Verified |
| **pystring** | 1.1.3 | `libOpenColorIO.dylib` (69 symbols) | BSD-3-Clause | Copyright (c) 2008-2010, Sony Pictures Imageworks Inc; All rights reserved. | Verified |
| **minizip-ng** | 4.2.2 | `libOpenColorIO.dylib` (259 local symbols) | Zlib | Copyright (C) Nathan Moinvaziri https://github.com/zlib-ng/minizip-ng. Copyright (C) 1998-2010 Gilles Vollant https://www.winimage.com/zLibDll/minizip.html. | Verified |
| **zlib** | 1.3.1 | `libOpenColorIO.dylib`, `libopenvdb.dylib` (static); `libOpenImageIO.dylib` and `silica-cycles-render` link the macOS system `/usr/lib/libz.1.dylib` | Zlib | Copyright (C) 1995-2024 Jean-loup Gailly and Mark Adler | Verified |
| **C-Blosc / BloscLZ** | 1.21.1 | `libopenvdb.dylib` (11 symbols) | BSD-3-Clause | Copyright (C) 2009-2018 Francesc Alted <francesc@blosc.org>. Copyright (C) 2019-present Blosc Development team <blosc@blosc.org>. Copyright (C) 2006 by Rob Landley <rob@landley.net>. | Verified |
| **LZ4** | Blosc 1.21.1 bundled copy | `libopenvdb.dylib` via Blosc (71 `_LZ4_` symbols) | BSD-2-Clause | Copyright (c) Yann Collet | Upstream notice file to add at release (LZ4 licence from the Blosc 1.21.1 source packet) |
| **xxHash (OIIO namespaced copy)** | 0.8.2 (register version) | `libOpenImageIO_Util.dylib` (`OpenImageIO::v3_1::xxhash`) | BSD-2-Clause | Copyright (c) 2012-2021 Yann Collet | Verified |
| **xxHash (zstd internal copy)** | zstd 1.5.7 internal copy | `silica-cycles-render`, `cycles` (`_ZSTD_XXH*`) | BSD-3-Clause (zstd licence) | Copyright (c) 2016-present, Facebook, Inc. All rights reserved. | Verified; Covered by the zstd attribution and licence above. |

Checked and **not included** in any bundled binary: libheif and libaom (removed by Moldavite's OpenImageIO rebuild), Cycles' GPL-noticed `third_party/atomic` headers (replaced, see the Cycles row), Open PGL and pybind11.

## 4. Host Dependencies (Not Bundled)

These components are supplied by macOS or the user's Maya installation:

- **Autodesk Maya 2027.3** (proprietary, including Maya's CPython 3.13, PySide6, shiboken6, NumPy, and PyOpenColorIO).
- **Autodesk MayaUSD 0.38.0 / OpenUSD 0.25.11** (including MayaUSD's OpenSubdiv 3.7.0, MaterialX 1.39.4, and host oneTBB `libtbb.12.dylib`). Linked at install time via `/Applications/Silica/Maya2027/cycles/maya-usd-sdk/lib`.
- **FFmpeg** (optional host CLI for video encoding and legacy image fallbacks).
- **macOS system runtime and frameworks** (Metal, MetalFX, Foundation, AppKit, CoreGraphics, etc.).

## 5. Pre-Distribution Checklist

1. `package-release.py --verify` fails if the staged `libOpenImageIO.dylib` defines any `_heif_` or `_aom_codec_` symbol. Keep `spike/cycles/build-oiio-noheif.zsh` in the Cycles build (it runs from `build-cycles-maya.zsh`).
2. Cycles must keep building without the `third_party/atomic` include path; `grep -rn atomic_ops.h` over the patched Cycles `src/` must stay empty, and `ninja -t deps` must list no `third_party/atomic` header.
3. Add the release-day upstream notice files: OIDN `third-party-programs*.txt` and its model-weights licence; Embree and oneTBB third-party notices; libjpeg-turbo `LICENSE.md` and `README.ijg`; libwebp `COPYING` and `PATENTS`; the LZ4 licence from the Blosc 1.21.1 source.
4. Stage with `python3 package-release.py <staging-dir>` and verify with `python3 package-release.py --verify <staging-dir>`. Inspect `<staging-dir>/release-manifest.json` and `<staging-dir>/licenses/`, including `licenses/third-party/`.
