set(classes
  vtkMetalRenderWindow
  vtkMetalRenderer
  vtkMetalDepthPeeler
  vtkMetalOrderIndependentTranslucentPass
  vtkMetalActor
  vtkMetalPolyDataMapper
  vtkMetalBatchedPolyDataMapper
  vtkMetalCompositePolyDataMapperDelegator
  vtkMetalPolyDataMapper2D
  vtkMetalImageMapper
  vtkMetalCamera
  vtkMetalProperty
  vtkMetalLight
  vtkMetalTexture
  vtkMetalHardwareSelector
  vtkMetalGlyph3DMapper
  vtkMetalGPUVolumeRayCastMapper
  vtkMetalProjectedTetrahedraMapper
  vtkMetalTextActor
  vtkMetalTextActor3D
  vtkMetalTextMapper
  vtkMetalBillboardTextActor3D
  vtkMetalImageSliceMapper
  vtkMetalImageResliceMapper
  vtkMetalLabeledContourMapper
  vtkMetalShaderProperty
  vtkMetalRayCastImageDisplayHelper)
set(headers)
set(sources)

# Standalone headers (not matching a .mm source)
list(APPEND headers vtkMetalPickTypes.h)

# Lightweight env-gated Metal render profiler (no VTK class instance).
# Instrumentation compiles to nothing unless VTK_METAL_ENABLE_PROFILE is ON.
option(VTK_METAL_ENABLE_PROFILE "Compile per-frame Metal render profiler instrumentation" OFF)
list(APPEND headers vtkMetalProfiler.h)
if(VTK_METAL_ENABLE_PROFILE)
  list(APPEND sources vtkMetalProfiler.mm)
endif()

# All Metal sources use .mm (Objective-C++) for Metal API access
foreach(class IN LISTS classes)
  list(APPEND sources ${class}.mm)
  list(APPEND headers ${class}.h)
endforeach()

# Platform-specific classes
if(APPLE_IOS)
  vtk_object_factory_declare(
    BASE vtkRenderWindow
    OVERRIDE vtkIOSMetalRenderWindow)
  list(APPEND sources vtkIOSMetalRenderWindow.mm)
  list(APPEND headers vtkIOSMetalRenderWindow.h)
elseif(APPLE)
  vtk_object_factory_declare(
    BASE vtkRenderWindow
    OVERRIDE vtkCocoaMetalRenderWindow)
  list(APPEND sources vtkCocoaMetalRenderWindow.mm)
  list(APPEND headers vtkCocoaMetalRenderWindow.h)
endif()

# Register the remaining Metal classes as factory overrides for their base
# classes (RenderingCore / RenderingVolume).  Each override carries a
# "RenderingBackend=Metal" override attribute so that the object factory can
# select the Metal classes at runtime via
# `--vtk-factory-prefer RenderingBackend=Metal` (used by the generic
# Rendering/Core test suite, mirroring the OpenGL and WebGPU backends).
vtk_object_factory_declare(
  BASE vtkRenderer
  OVERRIDE vtkMetalRenderer)
vtk_object_factory_declare(
  BASE vtkActor
  OVERRIDE vtkMetalActor)
vtk_object_factory_declare(
  BASE vtkPolyDataMapper
  OVERRIDE vtkMetalPolyDataMapper)
vtk_object_factory_declare(
  BASE vtkCompositePolyDataMapperDelegator
  OVERRIDE vtkMetalCompositePolyDataMapperDelegator)
vtk_object_factory_declare(
  BASE vtkGlyph3DMapper
  OVERRIDE vtkMetalGlyph3DMapper)
vtk_object_factory_declare(
  BASE vtkPolyDataMapper2D
  OVERRIDE vtkMetalPolyDataMapper2D)
vtk_object_factory_declare(
  BASE vtkImageMapper
  OVERRIDE vtkMetalImageMapper)
vtk_object_factory_declare(
  BASE vtkCamera
  OVERRIDE vtkMetalCamera)
vtk_object_factory_declare(
  BASE vtkLight
  OVERRIDE vtkMetalLight)
vtk_object_factory_declare(
  BASE vtkProperty
  OVERRIDE vtkMetalProperty)
vtk_object_factory_declare(
  BASE vtkTexture
  OVERRIDE vtkMetalTexture)
vtk_object_factory_declare(
  BASE vtkHardwareSelector
  OVERRIDE vtkMetalHardwareSelector)
vtk_object_factory_declare(
  BASE vtkGPUVolumeRayCastMapper
  OVERRIDE vtkMetalGPUVolumeRayCastMapper)
vtk_object_factory_declare(
  BASE vtkProjectedTetrahedraMapper
  OVERRIDE vtkMetalProjectedTetrahedraMapper)
vtk_object_factory_declare(
  BASE vtkTextActor
  OVERRIDE vtkMetalTextActor)
vtk_object_factory_declare(
  BASE vtkTextActor3D
  OVERRIDE vtkMetalTextActor3D)
vtk_object_factory_declare(
  BASE vtkTextMapper
  OVERRIDE vtkMetalTextMapper)
vtk_object_factory_declare(
  BASE vtkBillboardTextActor3D
  OVERRIDE vtkMetalBillboardTextActor3D)
vtk_object_factory_declare(
  BASE vtkImageSliceMapper
  OVERRIDE vtkMetalImageSliceMapper)
vtk_object_factory_declare(
  BASE vtkImageResliceMapper
  OVERRIDE vtkMetalImageResliceMapper)
vtk_object_factory_declare(
  BASE vtkLabeledContourMapper
  OVERRIDE vtkMetalLabeledContourMapper)
vtk_object_factory_declare(
  BASE vtkShaderProperty
  OVERRIDE vtkMetalShaderProperty)
vtk_object_factory_declare(
  BASE vtkRayCastImageDisplayHelper
  OVERRIDE vtkMetalRayCastImageDisplayHelper)
# Metal shader compilation - embed shader source as C++ string constant
vtk_encode_string(
  INPUT "Shaders/MetalShaders.metal"
  NAME "vtkMetalShaders"
  EXPORT_SYMBOL "VTKRENDERINGMETAL_EXPORT"
  EXPORT_HEADER "vtkRenderingMetalModule.h"
  HEADER_OUTPUT metal_shader_header
  SOURCE_OUTPUT metal_shader_source)
list(APPEND sources "${metal_shader_source}")
list(APPEND headers "${metal_shader_header}")

vtk_object_factory_configure(
  SOURCE_FILE vtk_object_factory_source
  HEADER_FILE vtk_object_factory_header
  EXPORT_MACRO "VTKRENDERINGMETAL_EXPORT"
  EXTRA_INCLUDES
  "<vtkObjectFactoryCollection.h>"
  "<vtkLogger.h>")

vtk_module_add_module(
  VTK::RenderingMetal
  HEADERS ${headers}
  SOURCES ${sources} ${vtk_object_factory_source}
  PRIVATE_HEADERS ${vtk_object_factory_header})

# Color read-back (GetPixelData / image-baseline regression tests / snapshots)
# requires the CAMetalLayer drawable to be blittable (framebufferOnly=NO) and
# copies the whole frame into a shared texture when ColorReadbackEnabled is on
# (applications can toggle that per capture; live rendering can leave it off).
# The offscreen render target lets captures/benchmarks render into a private
# texture instead of a CAMetalLayer drawable (whose nextDrawable is paced to
# the display refresh cadence on recent macOS). Both are optional in production
# and always enabled for the module test suites.
option(VTK_METAL_ENABLE_COLOR_READBACK "Compile Metal color read-back support" OFF)
option(VTK_METAL_ENABLE_OFFSCREEN_TARGET "Compile Metal offscreen render target support" OFF)
if(VTK_BUILD_TESTING)
  set(VTK_METAL_ENABLE_COLOR_READBACK ON)
  set(VTK_METAL_ENABLE_OFFSCREEN_TARGET ON)
endif()
set(_vtk_metal_definitions)
if(VTK_METAL_ENABLE_COLOR_READBACK)
  list(APPEND _vtk_metal_definitions VTK_METAL_ENABLE_COLOR_READBACK)
endif()
if(VTK_METAL_ENABLE_OFFSCREEN_TARGET)
  list(APPEND _vtk_metal_definitions VTK_METAL_ENABLE_OFFSCREEN_TARGET)
endif()
if(VTK_METAL_ENABLE_PROFILE)
  list(APPEND _vtk_metal_definitions VTK_METAL_PROFILE_ENABLED)
endif()
if(_vtk_metal_definitions)
  target_compile_definitions(vtkRenderingMetal PRIVATE ${_vtk_metal_definitions})
endif()

# Link Metal framework
if(APPLE_IOS)
  vtk_module_link(VTK::RenderingMetal PUBLIC "-framework Metal" "-framework QuartzCore" "-framework UIKit" "-framework Accelerate")
  if(VTK_REQUIRED_OBJCXX_FLAGS)
    set_source_files_properties(
      ${sources}
      PROPERTIES COMPILE_FLAGS "${VTK_REQUIRED_OBJCXX_FLAGS}")
  endif()
elseif(APPLE)
  vtk_module_link(VTK::RenderingMetal PUBLIC "-framework Metal" "-framework QuartzCore" "-framework Cocoa" "-framework Accelerate")
  if(VTK_REQUIRED_OBJCXX_FLAGS)
    set_source_files_properties(
      ${sources}
      PROPERTIES COMPILE_FLAGS "${VTK_REQUIRED_OBJCXX_FLAGS}")
  endif()
else()
  vtk_module_link(VTK::RenderingMetal PUBLIC "-framework Metal" "-framework QuartzCore")
endif()

vtk_add_test_mangling(VTK::RenderingMetal)
