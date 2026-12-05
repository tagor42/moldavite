#!/bin/zsh
# Rebuild OpenImageIO 3.1.16.0 without HEIF/AVIF and install it over Blender's prebuilt copy in
# WORK_DIR/cycles/lib/macos_arm64/openimageio, so Cycles links and bundles it.
#
#   zsh spike/cycles/build-oiio-noheif.zsh [WORK_DIR] [SCRATCH_DIR]
#
# Why: Blender's prebuilt OIIO links libheif 1.20.2 (LGPL-3.0-or-later) and libaom statically.
# A closed-source package cannot ship that without LGPL relinking materials, and Moldavite needs no
# HEIF/AVIF. Everything else follows Blender's recipe (build_files/build_environment/cmake/
# openimageio.cmake, its three patches in oiio-patches/, the same dependency versions from the
# prebuilt tree). libtiff 4.7.1 and robin-map 1.3.0 are built here: the prebuilt tree has them
# only inside OIIO. zlib comes from macOS. Headers are identical to the prebuilt ones (same
# version and options apart from the codec), so Cycles needs no rebuild against them.
#
# Idempotent: does nothing when the installed library already has no HEIF/AOM symbols.
# Downloads three source archives (OIIO, libtiff, robin-map) and checks Blender's hashes.
set -euo pipefail

here="${0:A:h}"
work="${1:-$HOME/silica-build/cycles}"
scratch="${2:-$work/oiio-noheif}"
libs="$work/cycles/lib/macos_arm64"
oiio_dir="$libs/openimageio"

heif_symbols() { nm -gU "$1" 2>/dev/null | grep -cE '_heif_|_aom_codec_' || true; }

if [[ -f "$oiio_dir/lib/libOpenImageIO.dylib" && "$(heif_symbols "$oiio_dir/lib/libOpenImageIO.dylib")" == 0 ]]; then
  echo "OpenImageIO without HEIF already installed in $oiio_dir"
  exit 0
fi

oiio_version=v3.1.16.0
oiio_url="https://github.com/AcademySoftwareFoundation/OpenImageIO/archive/refs/tags/$oiio_version.tar.gz"
oiio_md5=34e4f68d174c6768ce1d035d6f2f072f
tiff_url="https://download.osgeo.org/libtiff/tiff-4.7.1.tar.gz"
tiff_md5=f1044dd3b4466cc53464210148e08146
robinmap_url="https://github.com/Tessil/robin-map/archive/refs/tags/v1.3.0.tar.gz"
robinmap_sha256=a8424ad3b0affd4c57ed26f0f3d8a29604f0e1f2ef2089f497f614b1c94c7236

mkdir -p "$scratch/dl"
fetch() {  # name url kind expected
  local file="$scratch/dl/$1.tar.gz" got
  [[ -f "$file" ]] || curl -fsSL -o "$file" "$2"
  if [[ "$3" == md5 ]]; then got="$(md5 -q "$file")"; else got="$(shasum -a 256 "$file" | cut -d' ' -f1)"; fi
  if [[ "$got" != "$4" ]]; then
    echo "build-oiio-noheif: $1 hash mismatch ($got, expected $4)" >&2
    exit 1
  fi
}
fetch OpenImageIO-$oiio_version "$oiio_url" md5 $oiio_md5
fetch tiff-4.7.1 "$tiff_url" md5 $tiff_md5
fetch robin-map-v1.3.0 "$robinmap_url" sha256 $robinmap_sha256

src="$scratch/src"; build="$scratch/build"; prefix="$scratch/prefix"
if [[ "${scratch:t}" != oiio-noheif* ]]; then
  echo "build-oiio-noheif: SCRATCH_DIR must be a folder named oiio-noheif* (it is cleared)" >&2
  exit 1
fi
rm -rf -- "$src" "$build" "$prefix"
mkdir -p "$src" "$build" "$prefix"
for a in "$scratch"/dl/*.tar.gz; do tar --no-mac-metadata --no-xattrs -xzf "$a" -C "$src"; done
# Non-APFS volumes (exFAT) store metadata as ._ files; OIIO would take ._*.imageio for plugins.
find "$src" -name '._*' -delete

common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64
  -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  "-DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local" -DCMAKE_FIND_FRAMEWORK=LAST)

cmake -S "$src/tiff-4.7.1" -B "$build/tiff" $common -DCMAKE_INSTALL_PREFIX="$prefix/tiff" \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -Djpeg=ON -DJPEG_LIBRARY="$libs/jpeg/lib/libjpeg.a" -DJPEG_INCLUDE_DIR="$libs/jpeg/include" \
  -Dzlib=ON -Dlibdeflate=OFF -Dlzma=OFF -Djbig=OFF -Dzstd=OFF -Dwebp=OFF -Dlerc=OFF \
  -Dtiff-tests=OFF -Dtiff-tools=OFF -Dtiff-docs=OFF -Dtiff-contrib=OFF -Dcxx=OFF -Dsphinx=OFF
cmake --build "$build/tiff" --parallel
cmake --install "$build/tiff"

cmake -S "$src/robin-map-1.3.0" -B "$build/robinmap" $common -DCMAKE_INSTALL_PREFIX="$prefix/robinmap"
cmake --install "$build/robinmap"

# The prebuilt WebP has no CMake package; OIIO 3.1 finds WebP only through one.
mkdir -p "$prefix/webp-cmake"
cat > "$prefix/webp-cmake/WebPConfig.cmake" <<EOF
set(WebP_VERSION 1.6.0)
set(WebP_INCLUDE_DIRS "$libs/webp/include")
foreach(_t sharpyuv webp webpdemux libwebpmux)
  if(NOT TARGET WebP::\${_t})
    add_library(WebP::\${_t} STATIC IMPORTED)
  endif()
endforeach()
set_target_properties(WebP::sharpyuv PROPERTIES IMPORTED_LOCATION "$libs/webp/lib/libsharpyuv.a" INTERFACE_INCLUDE_DIRECTORIES "$libs/webp/include")
set_target_properties(WebP::webp PROPERTIES IMPORTED_LOCATION "$libs/webp/lib/libwebp.a" INTERFACE_INCLUDE_DIRECTORIES "$libs/webp/include" INTERFACE_LINK_LIBRARIES WebP::sharpyuv)
set_target_properties(WebP::webpdemux PROPERTIES IMPORTED_LOCATION "$libs/webp/lib/libwebpdemux.a" INTERFACE_INCLUDE_DIRECTORIES "$libs/webp/include" INTERFACE_LINK_LIBRARIES WebP::webp)
set_target_properties(WebP::libwebpmux PROPERTIES IMPORTED_LOCATION "$libs/webp/lib/libwebpmux.a" INTERFACE_INCLUDE_DIRECTORIES "$libs/webp/include" INTERFACE_LINK_LIBRARIES WebP::webp)
set(WebP_FOUND TRUE)
EOF
cat > "$prefix/webp-cmake/WebPConfigVersion.cmake" <<'EOF'
set(PACKAGE_VERSION 1.6.0)
set(PACKAGE_VERSION_COMPATIBLE TRUE)
if(PACKAGE_FIND_VERSION VERSION_GREATER PACKAGE_VERSION)
  set(PACKAGE_VERSION_COMPATIBLE FALSE)
endif()
if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)
  set(PACKAGE_VERSION_EXACT TRUE)
endif()
EOF

oiio_src="$src/OpenImageIO-${oiio_version#v}"
for p in openimageio.diff openimageio_dds_3d_5133.diff openimageio_psd.diff; do
  patch -p1 -N -d "$oiio_src" < "$here/oiio-patches/$p"
done

disabled=()
for pkg in Libheif libuhdr LibRaw JXL FFmpeg GIF Ptex OpenCV Freetype DCMTK OpenVDB Nuke Qt5 Qt6 R3DSDK Python3 pybind11 OpenGL; do
  disabled+=(-DCMAKE_DISABLE_FIND_PACKAGE_$pkg=ON)
done
sdk_path="$(xcrun --show-sdk-path)"
cmake -S "$oiio_src" -B "$build/oiio" $common -DCMAKE_INSTALL_PREFIX="$prefix/oiio" -DCMAKE_CXX_STANDARD=20 \
  -DBUILD_SHARED_LIBS=ON -DLINKSTATIC=OFF -DCMAKE_INSTALL_NAME_DIR=@rpath \
  "-DOpenImageIO_REQUIRED_DEPS=WebP;JPEG;TIFF;OpenEXR;PNG;OpenJPEG;fmt;Robinmap;ZLIB;pugixml;openjph;TBB;OpenColorIO" \
  -DUSE_LIBHEIF=OFF -DUSE_Libheif=OFF -DUSE_LIBRAW=OFF -DUSE_JXL=OFF -DUSE_FFMPEG=OFF -DUSE_GIF=OFF \
  -DUSE_PTEX=OFF -DUSE_OPENCV=OFF -DUSE_FREETYPE=OFF -DUSE_DCMTK=OFF -DUSE_OPENVDB=OFF -DUSE_NUKE=OFF \
  -DUSE_QT=OFF -DUSE_PYTHON=OFF -DUSE_TBB=ON -DUSE_OPENJPEG=ON -DUSE_OPENCOLORIO=ON -DUSE_WEBP=ON \
  -DOIIO_BUILD_TOOLS=ON -DOIIO_BUILD_TESTS=OFF -DBUILD_TESTING=OFF -DBUILD_DOCS=OFF -DINSTALL_DOCS=OFF \
  -DINSTALL_FONTS=OFF -DSTOP_ON_WARNING=OFF -DOpenImageIO_BUILD_MISSING_DEPS="" $disabled \
  -DZLIB_LIBRARY="$sdk_path/usr/lib/libz.tbd" -DZLIB_INCLUDE_DIR="$sdk_path/usr/include" \
  -DPNG_LIBRARY="$libs/png/lib/libpng.a" -DPNG_PNG_INCLUDE_DIR="$libs/png/include" \
  -DTIFF_LIBRARY="$prefix/tiff/lib/libtiff.a" -DTIFF_INCLUDE_DIR="$prefix/tiff/include" \
  -DJPEG_ROOT="$libs/jpeg" -Dlibjpeg-turbo_ROOT="$libs/jpeg" \
  -DUSE_EXTERNAL_PUGIXML=ON -DPUGIXML_LIBRARY="$libs/pugixml/lib/libpugixml.a" \
  -DPUGIXML_INCLUDE_DIR="$libs/pugixml/include" \
  -DOpenColorIO_DIR="$libs/opencolorio/lib/cmake/OpenColorIO" -DFMT_INCLUDE_DIR="$libs/fmt/include" \
  -Dfmt_ROOT="$libs/fmt" -DRobinmap_ROOT="$prefix/robinmap" -DWebP_DIR="$prefix/webp-cmake" \
  -DOpenJPEG_ROOT="$libs/openjpeg" -DOpenEXR_ROOT="$libs/openexr" -DImath_ROOT="$libs/imath" \
  -DTBB_ROOT="$libs/tbb" -Dopenjph_DIR="$libs/openjph/lib/cmake/openjph"
cmake --build "$build/oiio" --parallel
cmake --install "$build/oiio"

built="$prefix/oiio"
if [[ "$(heif_symbols "$built/lib/libOpenImageIO.3.1.16.dylib")" != 0 ]]; then
  echo "build-oiio-noheif: the rebuilt library still has HEIF/AOM symbols" >&2
  exit 1
fi

# Keep Blender's prebuilt copy once, then install over it in the prebuilt layout:
# flat dylib names with @rpath ids, @loader_path rpaths only (no build-machine paths).
backup="$scratch/blender-prebuilt-openimageio"
[[ -d "$backup" ]] || cp -Rp "$oiio_dir" "$backup"
oiio_lib="$oiio_dir/lib/libOpenImageIO.dylib"
util_lib="$oiio_dir/lib/libOpenImageIO_Util.dylib"
cp -f "$built/lib/libOpenImageIO.3.1.16.dylib" "$oiio_lib"
cp -f "$built/lib/libOpenImageIO_Util.3.1.16.dylib" "$util_lib"
fix_refs() {
  install_name_tool -change @rpath/libOpenImageIO.3.1.dylib @rpath/libOpenImageIO.dylib \
    -change @rpath/libOpenImageIO_Util.3.1.dylib @rpath/libOpenImageIO_Util.dylib "$1" 2>/dev/null
}
set_rpaths() {  # file wanted-rpath
  local r
  for r in $(otool -l "$1" | awk '/LC_RPATH/{f=1} f&&/ path /{print $2; f=0}'); do
    install_name_tool -delete_rpath "$r" "$1" 2>/dev/null
  done
  install_name_tool -add_rpath "$2" "$1" 2>/dev/null
}
install_name_tool -id @rpath/libOpenImageIO.dylib "$oiio_lib" 2>/dev/null
install_name_tool -id @rpath/libOpenImageIO_Util.dylib "$util_lib" 2>/dev/null
for f in "$oiio_lib" "$util_lib"; do fix_refs "$f"; set_rpaths "$f" @loader_path; done
for tool in iconvert idiff igrep iinfo maketx oiiotool; do
  cp -f "$built/bin/$tool" "$oiio_dir/bin/$tool"
  fix_refs "$oiio_dir/bin/$tool"
  set_rpaths "$oiio_dir/bin/$tool" @loader_path/../lib
done
for f in "$oiio_lib" "$util_lib" "$oiio_dir"/bin/*; do codesign -f -s - "$f" 2>/dev/null; done

formats="$(env -u DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH="$libs/openexr/lib:$libs/imath/lib:$libs/opencolorio/lib:$libs/tbb/lib:$libs/openjph/lib" \
  "$oiio_dir/bin/oiiotool" --help 2>&1 | grep 'Input formats supported')"
if [[ "$formats" != *openexr* || "$formats" == *heif* ]]; then
  echo "build-oiio-noheif: unexpected format list: $formats" >&2
  exit 1
fi
if [[ "$(heif_symbols "$oiio_lib")" != 0 ]]; then
  echo "build-oiio-noheif: installed library still has HEIF/AOM symbols" >&2
  exit 1
fi
echo "OpenImageIO $oiio_version without HEIF installed in $oiio_dir"
echo "$formats"
