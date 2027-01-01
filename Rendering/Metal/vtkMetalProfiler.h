// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
/**
 * @brief Lightweight env-gated Metal render profiler.
 *
 * Instrumentation is compiled in only with -DVTK_METAL_ENABLE_PROFILE=ON
 * (defines VTK_METAL_PROFILE_ENABLED) and is a runtime no-op unless the
 * VTK_METAL_PROFILE environment variable is set to a non-empty value other
 * than "0". Without the build option every entry point is an empty inline
 * and all call sites vanish; the release render path carries zero code.
 */

#ifndef vtkMetalProfiler_h
#define vtkMetalProfiler_h

#include <cstdint>

#include "vtkRenderingMetalModule.h" // for export macro

VTK_ABI_NAMESPACE_BEGIN

enum vtkMetalProfilePhase
{
  VTK_METAL_PROFILE_DEVICE_RENDER_TOTAL = 0,
  VTK_METAL_PROFILE_ACQUIRE_DRAWABLE,
  VTK_METAL_PROFILE_NEXT_DRAWABLE,
  VTK_METAL_PROFILE_COMMAND_BUFFER_CREATE,
  VTK_METAL_PROFILE_OPAQUE_PASS_SETUP,
  VTK_METAL_PROFILE_OPAQUE_ENCODE,
  VTK_METAL_PROFILE_TRANSLUCENT_ENCODE,
  VTK_METAL_PROFILE_MSAA_RESOLVE,
  VTK_METAL_PROFILE_VOLUME_ENCODE,
  VTK_METAL_PROFILE_VOLUME_BLIT,
  VTK_METAL_PROFILE_OVERLAY_PASS_SETUP,
  VTK_METAL_PROFILE_OVERLAY_ENCODE,
  VTK_METAL_PROFILE_READBACK_BLIT,
  VTK_METAL_PROFILE_PRESENT,
  VTK_METAL_PROFILE_COMMIT,
  VTK_METAL_PROFILE_MAPPER_RENDER_PIECE,
  VTK_METAL_PROFILE_MAPPER_INPUT_UPDATE,
  VTK_METAL_PROFILE_MAPPER_UPDATE_TEXTURE,
  VTK_METAL_PROFILE_MAPPER_PIPELINE_SETUP,
  VTK_METAL_PROFILE_MAPPER_UNIFORMS,
  VTK_METAL_PROFILE_MAPPER_BUNDLE_REPLAY,
  VTK_METAL_PROFILE_MAPPER_BUNDLE_REBUILD,
  VTK_METAL_PROFILE_APP_GL_DISPLAY,
  VTK_METAL_PROFILE_APP_GL_DRAW_CONTENT,
  VTK_METAL_PROFILE_APP_GL_RENDER_CALL,
  VTK_METAL_PROFILE_APP_METAL_RENDER,
  VTK_METAL_PROFILE_APP_METAL_RENDER_CALL,
  VTK_METAL_PROFILE_APP_RENDER_REQUEST,
  VTK_METAL_PROFILE_APP_SYNC_FRAME,
  VTK_METAL_PROFILE_APP_COALESCED_FLUSH,
  VTK_METAL_PROFILE_COUNT
};

enum vtkMetalProfileCounter
{
  VTK_METAL_COUNTER_FRAMES = 0,
  VTK_METAL_COUNTER_OFFSCREEN_FRAMES,
  VTK_METAL_COUNTER_COMMAND_BUFFERS,
  VTK_METAL_COUNTER_NEXT_DRAWABLE_CALLS,
  VTK_METAL_COUNTER_NEXT_DRAWABLE_NIL,
  VTK_METAL_COUNTER_PRESENTS,
  VTK_METAL_COUNTER_COMMITS,
  VTK_METAL_COUNTER_OPAQUE_ENCODERS,
  VTK_METAL_COUNTER_TRANSLUCENT_ENCODERS,
  VTK_METAL_COUNTER_VOLUME_ENCODERS,
  VTK_METAL_COUNTER_OVERLAY_ENCODERS,
  VTK_METAL_COUNTER_MSAA_RESOLVES,
  VTK_METAL_COUNTER_MAPPER_CALLS,
  VTK_METAL_COUNTER_MAPPER_INPUT_UPDATES,
  VTK_METAL_COUNTER_MAPPER_PIPELINE_SETUPS,
  VTK_METAL_COUNTER_MAPPER_BUNDLE_REPLAYS,
  VTK_METAL_COUNTER_MAPPER_BUNDLE_REBUILDS,
  VTK_METAL_COUNTER_BUNDLE_DRAW_COMMANDS,
  VTK_METAL_COUNTER_TEXTURE_COMPARE_CALLS,
  VTK_METAL_COUNTER_TEXTURE_COMPARE_BYTES,
  VTK_METAL_COUNTER_TEXTURE_UPLOADS,
  VTK_METAL_COUNTER_TEXTURE_UPLOAD_BYTES,
  VTK_METAL_COUNTER_APP_RENDER_REQUESTS,
  VTK_METAL_COUNTER_APP_METAL_RENDER_CALLS,
  VTK_METAL_COUNTER_APP_GL_DRAW_CALLS,
  VTK_METAL_COUNTER_COUNT
};

#if defined(VTK_METAL_PROFILE_ENABLED)

VTKRENDERINGMETAL_EXPORT bool vtkMetalProfilerIsEnabled();
VTKRENDERINGMETAL_EXPORT void vtkMetalProfilerAddCounter(int counter, uint64_t amount);
VTKRENDERINGMETAL_EXPORT void vtkMetalProfilerEvent(const char* name);
VTKRENDERINGMETAL_EXPORT const char* vtkMetalProfilerReportJSON();
VTKRENDERINGMETAL_EXPORT void vtkMetalProfilerReset();

/**
 * Scoped phase timer + os_signpost interval. Disabled scopes are inert.
 */
class VTKRENDERINGMETAL_EXPORT vtkMetalProfileScope
{
public:
  explicit vtkMetalProfileScope(int phase);
  ~vtkMetalProfileScope();
  void Stop();

private:
  vtkMetalProfileScope(const vtkMetalProfileScope&) = delete;
  vtkMetalProfileScope& operator=(const vtkMetalProfileScope&) = delete;

  uint64_t Start = 0;
  uint64_t SignpostId = 0;
  int Phase = 0;
  bool Active = false;
};

#else

// Instrumentation not compiled in: every entry point is an empty inline so the
// optimizer removes all call sites. Zero code, zero symbols, zero overhead.
inline bool vtkMetalProfilerIsEnabled() { return false; }
inline void vtkMetalProfilerAddCounter(int, uint64_t) {}
inline void vtkMetalProfilerEvent(const char*) {}
inline const char* vtkMetalProfilerReportJSON()
{
  return "{\"enabled\":false,\"phases\":{},\"counters\":{}}";
}
inline void vtkMetalProfilerReset() {}

class vtkMetalProfileScope
{
public:
  explicit vtkMetalProfileScope(int) {}
  void Stop() {}
};

#endif

VTK_ABI_NAMESPACE_END

#endif
