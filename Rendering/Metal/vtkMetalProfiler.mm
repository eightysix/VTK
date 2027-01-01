// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkMetalProfiler.h"

#if defined(VTK_METAL_PROFILE_ENABLED)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include <mach/mach_time.h>

#import <os/signpost.h>

VTK_ABI_NAMESPACE_BEGIN

namespace
{
const char* const kPhaseNames[VTK_METAL_PROFILE_COUNT] = {
  "device_render_total",
  "acquire_drawable",
  "next_drawable",
  "command_buffer_create",
  "opaque_pass_setup",
  "opaque_encode",
  "translucent_encode",
  "msaa_resolve",
  "volume_encode",
  "volume_blit",
  "overlay_pass_setup",
  "overlay_encode",
  "readback_blit",
  "present",
  "commit",
  "mapper_render_piece",
  "mapper_input_update",
  "mapper_update_texture",
  "mapper_pipeline_setup",
  "mapper_uniforms",
  "mapper_bundle_replay",
  "mapper_bundle_rebuild",
  "app_gl_display",
  "app_gl_draw_content",
  "app_gl_render_call",
  "app_metal_render",
  "app_metal_render_call",
  "app_render_request",
  "app_sync_frame",
  "app_coalesced_flush",
};

const char* const kCounterNames[VTK_METAL_COUNTER_COUNT] = {
  "frames",
  "offscreen_frames",
  "command_buffers",
  "next_drawable_calls",
  "next_drawable_nil",
  "presents",
  "commits",
  "opaque_encoders",
  "translucent_encoders",
  "volume_encoders",
  "overlay_encoders",
  "msaa_resolves",
  "mapper_calls",
  "mapper_input_updates",
  "mapper_pipeline_setups",
  "mapper_bundle_replays",
  "mapper_bundle_rebuilds",
  "bundle_draw_commands",
  "texture_compare_calls",
  "texture_compare_bytes",
  "texture_uploads",
  "texture_upload_bytes",
  "app_render_requests",
  "app_metal_render_calls",
  "app_gl_draw_calls",
};

bool EnvironmentEnabled()
{
  const char* value = std::getenv("VTK_METAL_PROFILE");
  return value && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

const bool gEnabled = EnvironmentEnabled();

std::vector<double> gSamplesUs[VTK_METAL_PROFILE_COUNT];
double gTotalUs[VTK_METAL_PROFILE_COUNT] = {};
double gLastUs[VTK_METAL_PROFILE_COUNT] = {};
double gMaxUs[VTK_METAL_PROFILE_COUNT] = {};
uint64_t gCounters[VTK_METAL_COUNTER_COUNT] = {};

mach_timebase_info_data_t gTimebase = {};

double NowUs()
{
  static const bool initialized = []() {
    mach_timebase_info(&gTimebase);
    return true;
  }();
  (void)initialized;
  return static_cast<double>(mach_absolute_time()) *
    static_cast<double>(gTimebase.numer) / static_cast<double>(gTimebase.denom) / 1000.0;
}

os_log_t ProfilerLog()
{
  static os_log_t log = os_log_create("org.vtk.metal.profiler", "render");
  return log;
}
}

bool vtkMetalProfilerIsEnabled()
{
  return gEnabled;
}

void vtkMetalProfilerAddCounter(int counter, uint64_t amount)
{
  if (!gEnabled || counter < 0 || counter >= VTK_METAL_COUNTER_COUNT)
  {
    return;
  }
  gCounters[counter] += amount;
}

void vtkMetalProfilerEvent(const char* name)
{
  if (!gEnabled || !name)
  {
    return;
  }
  os_signpost_event_emit(ProfilerLog(), OS_SIGNPOST_ID_EXCLUSIVE, "MetalEvent", "%{public}s", name);
}

vtkMetalProfileScope::vtkMetalProfileScope(int phase)
  : Phase(phase)
{
  if (!gEnabled || phase < 0 || phase >= VTK_METAL_PROFILE_COUNT)
  {
    return;
  }
  this->Active = true;
  this->Start = static_cast<uint64_t>(NowUs() * 1000.0);
  os_log_t log = ProfilerLog();
  this->SignpostId = os_signpost_id_generate(log);
  os_signpost_interval_begin(log, this->SignpostId, "MetalPhase", "%{public}s",
    kPhaseNames[phase]);
}

vtkMetalProfileScope::~vtkMetalProfileScope()
{
  this->Stop();
}

void vtkMetalProfileScope::Stop()
{
  if (!this->Active)
  {
    return;
  }
  this->Active = false;
  const uint64_t end = static_cast<uint64_t>(NowUs() * 1000.0);
  const double elapsedUs = static_cast<double>(end - this->Start) / 1000.0;
  gSamplesUs[this->Phase].push_back(elapsedUs);
  gTotalUs[this->Phase] += elapsedUs;
  gLastUs[this->Phase] = elapsedUs;
  if (elapsedUs > gMaxUs[this->Phase])
  {
    gMaxUs[this->Phase] = elapsedUs;
  }
  os_signpost_interval_end(ProfilerLog(), this->SignpostId, "MetalPhase",
    "%{public}s", kPhaseNames[this->Phase]);
}

const char* vtkMetalProfilerReportJSON()
{
  static std::string report;
  std::ostringstream out;
  out << "{\"enabled\":" << (gEnabled ? "true" : "false") << ",\"phases\":{";
  bool firstPhase = true;
  for (int i = 0; i < VTK_METAL_PROFILE_COUNT; ++i)
  {
    const auto& samples = gSamplesUs[i];
    if (samples.empty())
    {
      continue;
    }
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    const double p50 = sorted[(n - 1) * 50 / 100];
    const double p95 = sorted[(n - 1) * 95 / 100];
    if (!firstPhase)
    {
      out << ",";
    }
    firstPhase = false;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
      "\"%s\":{\"count\":%zu,\"total_ms\":%.3f,\"avg_us\":%.2f,\"p50_us\":%.2f,"
      "\"p95_us\":%.2f,\"max_us\":%.2f,\"last_us\":%.2f}",
      kPhaseNames[i], n, gTotalUs[i] / 1000.0, n ? gTotalUs[i] / static_cast<double>(n) : 0.0,
      p50, p95, gMaxUs[i], gLastUs[i]);
    out << buf;
  }
  out << "},\"counters\":{";
  for (int i = 0; i < VTK_METAL_COUNTER_COUNT; ++i)
  {
    if (i)
    {
      out << ",";
    }
    out << "\"" << kCounterNames[i] << "\":" << gCounters[i];
  }
  out << "}}";
  report = out.str();
  return report.c_str();
}

void vtkMetalProfilerReset()
{
  for (int i = 0; i < VTK_METAL_PROFILE_COUNT; ++i)
  {
    gSamplesUs[i].clear();
    gTotalUs[i] = 0.0;
    gLastUs[i] = 0.0;
    gMaxUs[i] = 0.0;
  }
  for (int i = 0; i < VTK_METAL_COUNTER_COUNT; ++i)
  {
    gCounters[i] = 0;
  }
}

VTK_ABI_NAMESPACE_END

#endif
