#!/bin/bash
#
# Build VTK with Metal support for iOS.
#
# Usage:
#   ./ios_metal_build.sh              # iOS build (fresh)
#   ./ios_metal_build.sh --resume     # iOS build (resume existing)
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_ios_metal"
RESUME=0

for arg in "$@"; do
  case "$arg" in
    --resume) RESUME=1 ;;
  esac
done

MIN_VERSION="16.0"
PLATFORM="iPhoneOS"

if [ "$RESUME" -eq 0 ]; then
  echo "Step 1: Removing build folder..."
  rm -rf "${BUILD_DIR}"
else
  echo "Step 1: Skipping clean (--resume), reusing existing build folder..."
fi

echo "Step 2: Running CMake..."
CMAKE_CMD=(cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -GNinja \
    -DCMAKE_SYSTEM_NAME:STRING=iOS \
    -DCMAKE_SYSTEM_PROCESSOR:STRING=arm64 \
    -DCMAKE_OSX_ARCHITECTURES:STRING=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET:STRING="${MIN_VERSION}" \
    -DCMAKE_BUILD_TYPE:STRING=Release \
    -DBUILD_SHARED_LIBS:BOOL=OFF \
    -DVTK_BUILD_EXAMPLES:BOOL=OFF \
    -DBUILD_TESTING:BOOL=OFF \
    -DVTK_BUILD_TESTING:STRING=OFF \
    -DVTK_ENABLE_WRAPPING:BOOL=OFF \
    -DVTK_ENABLE_REMOTE_MODULES:BOOL=ON \
    -DVTK_FORBID_DOWNLOADS:BOOL=ON \
    -DVTK_GROUP_ENABLE_Rendering:STRING=DONT_WANT \
    -DVTK_GROUP_ENABLE_StandAlone:STRING=DONT_WANT \
    -DVTK_GROUP_ENABLE_Imaging:STRING=DONT_WANT \
    -DVTK_GROUP_ENABLE_MPI:STRING=DONT_WANT \
    -DVTK_GROUP_ENABLE_Views:STRING=DONT_WANT \
    -DVTK_GROUP_ENABLE_Qt:STRING=DONT_WANT \
    -DVTK_GROUP_ENABLE_Web:STRING=DONT_WANT \
    -DVTK_MODULE_ENABLE_VTK_RenderingLICOpenGL2:STRING=DONT_WANT \
    -DVTK_MODULE_ENABLE_VTK_RenderingWebGPU:STRING=DONT_WANT \
    -DVTK_MODULE_ENABLE_VTK_RenderingMetal:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_RenderingOpenGL2:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_RenderingVolumeOpenGL2:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_RenderingImage:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_RenderingUI:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_RenderingCore:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_RenderingVolume:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_InteractionStyle:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_ImagingCore:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_ImagingMath:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_IOImage:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_FiltersCore:STRING=YES \
    -DVTK_MODULE_ENABLE_VTK_DICOM:STRING=YES \
    -DUSE_GDCM:BOOL=ON \
    -DUSE_ITK_GDCM:BOOL=OFF \
    -DGDCM_DIR:STRING="/Users/macair/Developer/Swift/Frameworks/gdcm/lib/gdcm-3.0" \
    -DVTK_METAL_ENABLE_COLOR_READBACK:BOOL=ON \
    -DVTK_METAL_ENABLE_OFFSCREEN_TARGET:BOOL=ON \
    -DAPPLE_IOS:BOOL=ON \
    -DCMAKE_INSTALL_PREFIX:PATH="${BUILD_DIR}/install" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS:BOOL=ON)

"${CMAKE_CMD[@]}"

echo "Step 2a: Pointing clangd at this build..."
"${SCRIPT_DIR}/clangd_switch.sh" ios

echo "Step 3: Building..."
cmake --build "${BUILD_DIR}" -j"$(sysctl -n hw.ncpu)"

echo "Step 4: Installing..."
cmake --install "${BUILD_DIR}"

echo "Step 5: Creating framework (shallow bundle for iOS)..."
FRAMEWORK_DIR="${BUILD_DIR}/frameworks/vtk.framework"
mkdir -p "${FRAMEWORK_DIR}/Headers"

VTK_INCLUDE_DIR=$(find "${BUILD_DIR}/install/include" -maxdepth 1 -type d -name "vtk-*" | head -1)
if [ -z "${VTK_INCLUDE_DIR}" ]; then
  echo "Error: Could not find VTK include directory in ${BUILD_DIR}/install/include/"
  exit 1
fi
cp -r "${VTK_INCLUDE_DIR}/" "${FRAMEWORK_DIR}/Headers/"

# Install the generated object-factory headers (VTK marks them PRIVATE_HEADERS,
# so cmake --install omits them). The app registers the selected backend's
# factory explicitly at launch, so it needs the declarations in its includes.
for _factory_header in \
  "${BUILD_DIR}/Rendering/Metal/vtkRenderingMetalObjectFactory.h" \
  "${BUILD_DIR}/Rendering/OpenGL2/vtkRenderingOpenGL2ObjectFactory.h" \
  "${BUILD_DIR}/Rendering/VolumeOpenGL2/vtkRenderingVolumeOpenGL2ObjectFactory.h"; do
  if [ -f "${_factory_header}" ]; then
    cp "${_factory_header}" "${FRAMEWORK_DIR}/Headers/"
  else
    echo "Warning: missing generated factory header ${_factory_header}"
  fi
done

echo "Step 5a: Merging static libraries..."
LIBTOOL_INPUT=$(find "${BUILD_DIR}/install/lib" -name "*.a" | tr '\n' ' ')
libtool -static -o "${FRAMEWORK_DIR}/vtk" ${LIBTOOL_INPUT}

echo "Step 5b: Creating Info.plist..."
cat > "${FRAMEWORK_DIR}/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>vtk</string>
    <key>CFBundleIdentifier</key>
    <string>org.vtk.metal</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>VTK</string>
    <key>CFBundlePackageType</key>
    <string>FMWK</string>
    <key>CFBundleShortVersionString</key>
    <string>9.6</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>CFBundleSupportedPlatforms</key>
    <array>
        <string>${PLATFORM}</string>
    </array>
    <key>MinimumOSVersion</key>
    <string>${MIN_VERSION}</string>
</dict>
</plist>
PLIST

echo "Done! Framework created at ${FRAMEWORK_DIR}"
