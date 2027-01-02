// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

// Spike driver: compare vtkMetalImageResliceMapper GPU path against the CPU
// vtkImageResliceMapper path on scalar oblique MPR + slabs, then benchmark.

#include "vtkCocoaMetalRenderWindow.h"
#include "vtkColorTransferFunction.h"
#include "vtkImageBSplineInterpolator.h"
#include "vtkImageData.h"
#include "vtkImageInterpolator.h"
#include "vtkImageProperty.h"
#include "vtkImageResliceMapper.h"
#include "vtkImageResliceToColors.h"
#include "vtkImageStencilData.h"
#include "vtkImageSlice.h"
#include "vtkLookupTable.h"
#include "vtkMatrix4x4.h"
#include "vtkMetalCamera.h"
#include "vtkMetalImageResliceMapper.h"
#include "vtkMetalRenderer.h"
#include "vtkNew.h"
#include "vtkObjectFactory.h"
#include "vtkPlane.h"
#include "vtkPlaneCollection.h"
#include "vtkPoints.h"
#include "vtkRenderer.h"
#include "vtkThinPlateSplineTransform.h"
#include "vtkTransform.h"
#include "vtkImageSliceMapper.h"
#include "vtkRenderWindow.h"
#include "vtkUnsignedCharArray.h"
#include "vtkVariant.h"
#include "vtkAutoInit.h"
VTK_MODULE_INIT(vtkRenderingMetal);

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace
{

vtkSmartPointer<vtkImageData> MakeVolume(int nx, int ny, int nz, double sx, double sy, double sz)
{
  vtkNew<vtkImageData> vol;
  vol->SetDimensions(nx, ny, nz);
  vol->SetSpacing(sx, sy, sz);
  vol->SetOrigin(0.0, 0.0, 0.0);
  vol->AllocateScalars(VTK_FLOAT, 1);
  float* p = static_cast<float*>(vol->GetScalarPointer());
  for (int k = 0; k < nz; ++k)
  {
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i)
      {
        float x = static_cast<float>(i), y = static_cast<float>(j), z = static_cast<float>(k);
        float v = 400.0f + 250.0f * std::sin(x * 0.17f + z * 0.11f) +
          180.0f * std::cos(y * 0.13f - z * 0.07f) +
          90.0f * std::sin((x + y) * 0.31f) +
          (x > nx * 0.45f && x < nx * 0.62f && y > ny * 0.3f && y < ny * 0.55f ? 280.0f : 0.0f) +
          (z > nz * 0.4f ? 120.0f : 0.0f);
        p[(k * ny + j) * nx + i] = v;
      }
    }
  }
  vol->Modified();
  return vol;
}

vtkSmartPointer<vtkImageData> MakeVolumeTyped(int nx, int ny, int nz, double sx, double sy,
  double sz, int vtkType)
{
  vtkNew<vtkImageData> vol;
  vol->SetDimensions(nx, ny, nz);
  vol->SetSpacing(sx, sy, sz);
  vol->SetOrigin(0.0, 0.0, 0.0);
  vol->AllocateScalars(vtkType, 1);
  unsigned char* pu8 = static_cast<unsigned char*>(vol->GetScalarPointer());
  unsigned short* pu16 = static_cast<unsigned short*>(vol->GetScalarPointer());
  float* pf = static_cast<float*>(vol->GetScalarPointer());
  for (int k = 0; k < nz; ++k)
  {
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i)
      {
        float x = static_cast<float>(i), y = static_cast<float>(j), z = static_cast<float>(k);
        float v = 400.0f + 250.0f * std::sin(x * 0.17f + z * 0.11f) +
          180.0f * std::cos(y * 0.13f - z * 0.07f) +
          90.0f * std::sin((x + y) * 0.31f) +
          (x > nx * 0.45f && x < nx * 0.62f && y > ny * 0.3f && y < ny * 0.55f ? 280.0f : 0.0f) +
          (z > nz * 0.4f ? 120.0f : 0.0f);
        v = std::max(0.0f, std::min(1000.0f, v));
        size_t idx = (k * ny + j) * nx + i;
        if (vtkType == VTK_UNSIGNED_CHAR) pu8[idx] = static_cast<unsigned char>(v * 255.0f / 1000.0f);
        else if (vtkType == VTK_UNSIGNED_SHORT) pu16[idx] = static_cast<unsigned short>(v * 65535.0f / 1000.0f);
        else pf[idx] = v;
      }
    }
  }
  vol->Modified();
  return vol;
}

vtkSmartPointer<vtkLookupTable> MakeLut()
{
  vtkNew<vtkLookupTable> lut;
  const int n = 256;
  lut->SetNumberOfTableValues(n);
  lut->SetTableRange(0.0, 1000.0);
  for (int i = 0; i < n; ++i)
  {
    double t = static_cast<double>(i) / (n - 1);
    double r = std::min(1.0, t * 2.0);
    double g = std::max(0.0, std::min(1.0, t * 2.0 - 0.5));
    double b = std::max(0.0, t * 2.0 - 1.0);
    double a = (t < 0.15) ? 0.0 : 1.0;
    lut->SetTableValue(i, r, g, b, a);
  }
  lut->Build();
  return lut;
}

template <typename T>
void FillScalarRange(vtkImageData* vol, double lo, double hi)
{
  int dims[3];
  vol->GetDimensions(dims);
  T* p = static_cast<T*>(vol->GetScalarPointer());
  for (int k = 0; k < dims[2]; ++k)
  {
    for (int j = 0; j < dims[1]; ++j)
    {
      for (int i = 0; i < dims[0]; ++i)
      {
        float x = static_cast<float>(i), y = static_cast<float>(j), z = static_cast<float>(k);
        float v = 400.0f + 250.0f * std::sin(x * 0.17f + z * 0.11f) +
          180.0f * std::cos(y * 0.13f - z * 0.07f) +
          90.0f * std::sin((x + y) * 0.31f) +
          (x > dims[0] * 0.45f && x < dims[0] * 0.62f && y > dims[1] * 0.3f &&
              y < dims[1] * 0.55f
              ? 280.0f
              : 0.0f) +
          (z > dims[2] * 0.4f ? 120.0f : 0.0f);
        double t = std::max(0.0, std::min(1.0, v / 1000.0));
        p[(k * dims[1] + j) * dims[0] + i] = static_cast<T>(lo + (hi - lo) * t);
      }
    }
  }
  vol->Modified();
}

vtkSmartPointer<vtkImageData> MakeScalarVolumeRange(int nx, int ny, int nz, double sx, double sy,
  double sz, int vtkType, double lo, double hi)
{
  vtkNew<vtkImageData> vol;
  vol->SetDimensions(nx, ny, nz);
  vol->SetSpacing(sx, sy, sz);
  vol->SetOrigin(0.0, 0.0, 0.0);
  vol->AllocateScalars(vtkType, 1);
  switch (vtkType)
  {
    case VTK_UNSIGNED_CHAR:
      FillScalarRange<unsigned char>(vol, lo, hi);
      break;
    case VTK_CHAR:
      FillScalarRange<char>(vol, lo, hi);
      break;
    case VTK_SIGNED_CHAR:
      FillScalarRange<signed char>(vol, lo, hi);
      break;
    case VTK_UNSIGNED_SHORT:
      FillScalarRange<unsigned short>(vol, lo, hi);
      break;
    case VTK_SHORT:
      FillScalarRange<short>(vol, lo, hi);
      break;
    case VTK_UNSIGNED_INT:
      FillScalarRange<unsigned int>(vol, lo, hi);
      break;
    case VTK_INT:
      FillScalarRange<int>(vol, lo, hi);
      break;
    case VTK_FLOAT:
      FillScalarRange<float>(vol, lo, hi);
      break;
    case VTK_DOUBLE:
      FillScalarRange<double>(vol, lo, hi);
      break;
    default:
      break;
  }
  return vol;
}

vtkSmartPointer<vtkImageData> MakeColorVolume(int nx, int ny, int nz, double sx, double sy,
  double sz, int components, bool withAlpha, int vtkType = VTK_UNSIGNED_CHAR)
{
  vtkNew<vtkImageData> vol;
  vol->SetDimensions(nx, ny, nz);
  vol->SetSpacing(sx, sy, sz);
  vol->SetOrigin(0.0, 0.0, 0.0);
  vol->AllocateScalars(vtkType, components);
  auto sample = [withAlpha](int i, int j, int k, int c) -> double {
    double v = 128.0;
    if (c == 0)
      v = 128.0 + 100.0 * std::sin(i * 0.19 + k * 0.11);
    else if (c == 1)
      v = 128.0 + 100.0 * std::cos(j * 0.17 - k * 0.13);
    else if (c == 2)
      v = 128.0 + 100.0 * std::sin((i + j) * 0.23);
    else
      v = withAlpha ? 180.0 + 70.0 * std::sin((i - j) * 0.27) : 255.0;
    return std::max(0.0, std::min(255.0, v));
  };
  for (int k = 0; k < nz; ++k)
  {
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i)
      {
        size_t idx = (static_cast<size_t>(k) * ny + j) * nx + i;
        if (vtkType == VTK_UNSIGNED_CHAR)
        {
          unsigned char* px = static_cast<unsigned char*>(vol->GetScalarPointer()) +
            idx * components;
          for (int c = 0; c < components; ++c)
          {
            px[c] = static_cast<unsigned char>(sample(i, j, k, c));
          }
        }
        else if (vtkType == VTK_UNSIGNED_SHORT)
        {
          unsigned short* px = static_cast<unsigned short*>(vol->GetScalarPointer()) +
            idx * components;
          for (int c = 0; c < components; ++c)
          {
            px[c] = static_cast<unsigned short>(sample(i, j, k, c) * 257.0);
          }
        }
        else
        {
          float* px = static_cast<float*>(vol->GetScalarPointer()) + idx * components;
          for (int c = 0; c < components; ++c)
          {
            px[c] = static_cast<float>(sample(i, j, k, c) / 255.0);
          }
        }
      }
    }
  }
  vol->Modified();
  return vol;
}

vtkSmartPointer<vtkImageData> MakeExtentVolume(int nx, int ny, int nz, double sx, double sy,
  double sz, const int extentMin[3], const double origin[3])
{
  vtkNew<vtkImageData> vol;
  vol->SetExtent(extentMin[0], extentMin[0] + nx - 1, extentMin[1], extentMin[1] + ny - 1,
    extentMin[2], extentMin[2] + nz - 1);
  vol->SetSpacing(sx, sy, sz);
  vol->SetOrigin(origin[0], origin[1], origin[2]);
  vol->AllocateScalars(VTK_FLOAT, 1);
  float* p = static_cast<float*>(vol->GetScalarPointer());
  for (int k = 0; k < nz; ++k)
  {
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i)
      {
        float x = static_cast<float>(i), y = static_cast<float>(j), z = static_cast<float>(k);
        p[(k * ny + j) * nx + i] = 400.0f + 250.0f * std::sin(x * 0.17f + z * 0.11f) +
          180.0f * std::cos(y * 0.13f - z * 0.07f) +
          90.0f * std::sin((x + y) * 0.31f);
      }
    }
  }
  vol->Modified();
  return vol;
}

struct Capture
{
  int w = 0, h = 0;
  std::vector<unsigned char> rgba;
};

void RenderAndCapture(vtkCocoaMetalRenderWindow* renWin, Capture& cap)
{
  renWin->Render();
  renWin->WaitForCompletion();
  const int* sz = renWin->GetSize();
  int w = sz[0], h = sz[1];
  cap.w = w;
  cap.h = h;
  vtkNew<vtkUnsignedCharArray> out;
  renWin->GetRGBACharPixelData(0, 0, w - 1, h - 1, 0, out);
  cap.rgba.resize(static_cast<size_t>(w) * h * 4);
  if (out->GetNumberOfTuples() == static_cast<vtkIdType>(w) * h)
  {
    memcpy(cap.rgba.data(), out->GetPointer(0), cap.rgba.size());
  }
  else
  {
    std::cerr << "Unexpected readback size: " << out->GetNumberOfTuples() << " vs " << w * h
              << std::endl;
    cap.rgba.assign(cap.rgba.size(), 0);
  }
}

void SetCpuMode(bool cpu)
{
  if (cpu)
  {
    setenv("VTK_METAL_RESLICE_DISABLE", "1", 1);
  }
  else
  {
    unsetenv("VTK_METAL_RESLICE_DISABLE");
  }
}

bool gFailed = false;

void Compare(const char* name, const Capture& cpu, const Capture& gpu, double meanLimit = 0.1,
  double pctOver32Limit = 0.05)
{
  if (cpu.w != gpu.w || cpu.h != gpu.h || cpu.rgba.size() != gpu.rgba.size())
  {
    std::cout << name << ": size mismatch" << std::endl;
    gFailed = true;
    return;
  }
  double sumAbs = 0.0;
  int maxDiff = 0;
  int over2 = 0, over8 = 0, over32 = 0;
  size_t npx = static_cast<size_t>(cpu.w) * cpu.h;
  for (size_t i = 0; i < npx; ++i)
  {
    int dmax = 0;
    for (int c = 0; c < 3; ++c)
    {
      int d = std::abs(static_cast<int>(cpu.rgba[i * 4 + c]) -
        static_cast<int>(gpu.rgba[i * 4 + c]));
      sumAbs += d;
      dmax = std::max(dmax, d);
    }
    maxDiff = std::max(maxDiff, dmax);
    if (dmax > 2) ++over2;
    if (dmax > 8) ++over8;
    if (dmax > 32) ++over32;
  }
  double meanAbs = sumAbs / (npx * 3.0);
  double pctOver32 = 100.0 * over32 / npx;
  std::cout << name << ": meanAbs=" << meanAbs << " max=" << maxDiff
            << " >2=" << (100.0 * over2 / npx) << "% >8=" << (100.0 * over8 / npx)
            << "% >32=" << pctOver32 << "%" << std::endl;
  if (meanAbs > meanLimit || pctOver32 > pctOver32Limit)
  {
    std::cout << "  PARITY FAILURE: " << name << std::endl;
    gFailed = true;
  }
}

struct Scenario
{
  const char* Name;
  int slabType;
  double slabThickness;
  bool useLut;
  bool nearest;
};

struct Harness
{
  vtkNew<vtkCocoaMetalRenderWindow> renWin;
  vtkNew<vtkMetalRenderer> ren;
  vtkNew<vtkMetalCamera> cam;
  vtkSmartPointer<vtkMetalImageResliceMapper> mapper;
  vtkNew<vtkImageSlice> slice;
  vtkSmartPointer<vtkImageProperty> prop;
  vtkSmartPointer<vtkImageData> vol;
  vtkSmartPointer<vtkLookupTable> lut;
  int w = 0, h = 0;
  double scalarMin = 0.0;
  double scalarMax = 1000.0;

  void Init(vtkSmartPointer<vtkImageData> volume, int width, int height)
  {
    vol = volume;
    scalarMin = 0.0;
    scalarMax = (vol->GetScalarType() == VTK_UNSIGNED_CHAR)
      ? 255.0
      : ((vol->GetScalarType() == VTK_UNSIGNED_SHORT) ? 65535.0 : 1000.0);
    w = width;
    h = height;
    renWin->SetSize(w, h);
    renWin->SetMultiSamples(0);
    renWin->SetOffScreenRendering(true);
    renWin->Initialize();
    ren->SetBackground(0.0, 0.0, 0.0);
    ren->SetActiveCamera(cam);
    renWin->AddRenderer(ren);

    // Force our Metal prototype explicitly (the object factory override is
    // checked separately).
    mapper.TakeReference(vtkMetalImageResliceMapper::New());
    mapper->SetInputData(vol);
    mapper->SliceFacesCameraOn();
    mapper->SliceAtFocalPointOn();
    mapper->BorderOff();
    mapper->JumpToNearestSliceOff();
    mapper->AutoAdjustImageQualityOff();
    mapper->SeparateWindowLevelOperationOff();
    mapper->ResampleToScreenPixelsOn();
    mapper->SetSlabSampleFactor(1);
    mapper->SetImageSampleFactor(1);

    prop = vtkSmartPointer<vtkImageProperty>::New();
    slice->SetMapper(mapper);
    slice->SetProperty(prop);
    ren->AddViewProp(slice);

    double* b = vol->GetBounds();
    double center[3] = { 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5]) };
    double dir[3] = { 0.32, -0.47, 0.82 };
    double n = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    dir[0] /= n;
    dir[1] /= n;
    dir[2] /= n;
    cam->ParallelProjectionOn();
    cam->SetFocalPoint(center);
    cam->SetPosition(center[0] + dir[0] * 600.0, center[1] + dir[1] * 600.0,
      center[2] + dir[2] * 600.0);
    cam->SetViewUp(0.15, 0.85, 0.25);
    cam->SetParallelScale(0.52 * std::max({ b[1] - b[0], b[3] - b[2], b[5] - b[4] }));
    ren->ResetCameraClippingRange();
  }

  void Configure(const Scenario& sc)
  {
    mapper->SetSlabType(sc.slabType);
    mapper->SetSlabThickness(sc.slabThickness);
    prop->SetInterpolationType(
      sc.nearest ? VTK_NEAREST_INTERPOLATION : VTK_LINEAR_INTERPOLATION);
    if (sc.useLut)
    {
      if (!lut)
      {
        lut = MakeLut();
      }
      prop->SetLookupTable(lut);
      prop->UseLookupTableScalarRangeOn();
      prop->SetColorWindow(scalarMax);
      prop->SetColorLevel(scalarMax * 0.5);
    }
    else
    {
      prop->SetLookupTable(nullptr);
      prop->UseLookupTableScalarRangeOff();
      const double span = scalarMax - scalarMin;
      prop->SetColorWindow(span * 0.9);
      prop->SetColorLevel(scalarMin + 0.5 * span);
    }
    prop->Modified();
    mapper->Modified();
  }

  void RequireGPU(const char* name)
  {
    if (!mapper->GetGPUUsedLastRender())
    {
      std::cout << "  GPU PATH NOT USED: " << name << std::endl;
      gFailed = true;
    }
  }

  double Bench(int frames)
  {
    for (int i = 0; i < 3; ++i)
    {
      ren->GetActiveCamera()->Azimuth(0.05);
      renWin->Render();
      renWin->WaitForCompletion();
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < frames; ++i)
    {
      ren->GetActiveCamera()->Azimuth(0.05);
      renWin->Render();
      renWin->WaitForCompletion();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / frames;
  }
};

} // namespace

int main(int argc, char* argv[])
{
  vtkObjectFactory::SetPreferences("RenderingBackend=Metal");

  // Verify the factory override is wired.
  {
    vtkSmartPointer<vtkImageResliceMapper> probe = vtkImageResliceMapper::New();
    std::cout << "vtkImageResliceMapper::New -> " << probe->GetClassName() << std::endl;
    vtkSmartPointer<vtkImageSliceMapper> probe2 = vtkImageSliceMapper::New();
    std::cout << "vtkImageSliceMapper::New -> " << probe2->GetClassName() << std::endl;
    vtkSmartPointer<vtkRenderWindow> probe3 = vtkRenderWindow::New();
    std::cout << "vtkRenderWindow::New -> " << probe3->GetClassName() << std::endl;
  }

  auto smallVol = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
  const Scenario scenarios[] = {
    { "oblique-linear-single", VTK_IMAGE_SLAB_MAX, 0.0, false, false },
    { "oblique-nearest-single", VTK_IMAGE_SLAB_MAX, 0.0, false, true },
    { "slab-mip-10mm-default", VTK_IMAGE_SLAB_MAX, 10.0, false, false },
    { "slab-minip-10mm-lut", VTK_IMAGE_SLAB_MIN, 10.0, true, false },
    { "slab-mean-10mm-lut", VTK_IMAGE_SLAB_MEAN, 10.0, true, false },
    { "slab-sum-10mm-default", VTK_IMAGE_SLAB_SUM, 10.0, false, false },
  };

  {
    Harness h;
    h.Init(smallVol, 256, 256);
    for (const auto& sc : scenarios)
    {
      h.Configure(sc);
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      Compare(sc.Name, cpu, gpu);
    }
  }

  // Scalar shift/scale (applied per interpolated sample, including slab modes).
  {
    Harness h;
    h.Init(smallVol, 256, 256);
    Scenario sc{ "scalar-shift-scale", VTK_IMAGE_SLAB_MEAN, 10.0, false, false };
    h.Configure(sc);
    h.mapper->GetImageReslice()->SetScalarShift(50.0);
    h.mapper->GetImageReslice()->SetScalarScale(0.75);
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu);
  }

  // Colored background + partial opacity (app overlay style).
  {
    Harness h;
    h.Init(smallVol, 256, 256);
    h.ren->SetBackground(0.12, 0.18, 0.25);
    Scenario sc{ "lut-alpha-opacity-colored-bg", VTK_IMAGE_SLAB_MEAN, 10.0, true, false };
    h.Configure(sc);
    h.prop->SetOpacity(0.6);
    h.prop->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    Compare(sc.Name, cpu, gpu);
  }

  // Interactive path: ResampleToScreenPixelsOff uses the offscreen resample
  // layout and matches the CPU off/texture path.
  {
    Harness h;
    h.Init(smallVol, 256, 256);
    Scenario sc{ "interactive-off-vs-cpu-off", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    Capture cpu, gpu;
    SetCpuMode(false);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  {
    // Interactive off mode with coarse image sample factor.
    Harness h;
    h.Init(smallVol, 256, 256);
    Scenario sc{ "interactive-off-image-sample-factor-4", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->SetImageSampleFactor(4);
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->SetImageSampleFactor(4);
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  {
    // Interactive off mode with mapper border on.
    Harness h;
    h.Init(smallVol, 256, 256);
    Scenario sc{ "interactive-off-border-on", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
    h.Configure(sc);
    h.mapper->BorderOn();
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  {
    // Interactive off mode with clipping plane.
    Harness h;
    h.Init(smallVol, 256, 256);
    Scenario sc{ "interactive-off-clipping-plane", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    vtkNew<vtkPlane> plane1;
    plane1->SetOrigin(35.0, 30.0, 20.0);
    plane1->SetNormal(1.0, 0.2, 0.1);
    h.mapper->AddClippingPlane(plane1);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  {
    // Interactive off mode with separate window/level operation.
    Harness h;
    h.Init(smallVol, 256, 256);
    Scenario sc{ "interactive-off-separate-window-level", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.mapper->SeparateWindowLevelOperationOn();
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  // Expanded feature parity: scalar types, nonzero extents, RGB/RGBA,
  // log LUT, range override, separate window/level, clipping planes.
  {
    struct RangeCase
    {
      const char* Name;
      int Type;
      double Lo;
      double Hi;
    };
    const RangeCase cases[] = {
      { "int8", VTK_SIGNED_CHAR, -100.0, 100.0 },
      { "char", VTK_CHAR, -100.0, 100.0 },
      { "int16", VTK_SHORT, -1000.0, 1000.0 },
      { "uint32", VTK_UNSIGNED_INT, 0.0, 100000.0 },
      { "int32", VTK_INT, -50000.0, 50000.0 },
      { "float64", VTK_DOUBLE, 0.0, 1000.0 },
    };
    for (const auto& tc : cases)
    {
      auto volume = MakeScalarVolumeRange(64, 56, 32, 0.9, 0.9, 1.1, tc.Type, tc.Lo, tc.Hi);
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = tc.Lo;
      h.scalarMax = tc.Hi;
      Scenario sc{ tc.Name, VTK_IMAGE_SLAB_MAX, 10.0, false, false };
      h.Configure(sc);
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(tc.Name);
      Compare(tc.Name, cpu, gpu);
    }
  }

  {
    const int extentMin[3] = { 4, 2, 1 };
    const double origin[3] = { 10.0, -4.0, 7.0 };
    auto volume = MakeExtentVolume(56, 48, 28, 1.0, 1.0, 1.25, extentMin, origin);
    for (int separate = 0; separate <= 1; ++separate)
    {
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = 0.0;
      h.scalarMax = 1000.0;
      Scenario sc{ separate ? "nonzero-extent-separate" : "nonzero-extent",
        VTK_IMAGE_SLAB_MAX, 10.0, false, false };
      h.Configure(sc);
      if (separate)
      {
        h.mapper->SeparateWindowLevelOperationOn();
        h.mapper->Modified();
      }
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
  }

  {
    struct ColorCase
    {
      const char* Name;
      int Components;
      bool Slab;
      bool Opacity;
    };
    const ColorCase cases[] = {
      { "rgb3-linear", 3, false, false },
      { "rgb4-linear", 4, false, false },
      { "rgb3-mip10", 3, true, false },
      { "rgba4-mip10-alpha-bg", 4, true, true },
    };
    for (const auto& cc : cases)
    {
      auto volume = MakeColorVolume(64, 56, 32, 1.0, 1.0, 1.25, cc.Components, cc.Components == 4);
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = 0.0;
      h.scalarMax = 255.0;
      if (cc.Opacity)
      {
        h.ren->SetBackground(0.12, 0.18, 0.25);
      }
      Scenario sc{ cc.Name, VTK_IMAGE_SLAB_MAX, cc.Slab ? 10.0 : 0.0, false, false };
      h.Configure(sc);
      h.prop->SetColorWindow(255.0);
      h.prop->SetColorLevel(127.5);
      if (cc.Opacity)
      {
        h.prop->SetOpacity(0.7);
      }
      h.prop->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(cc.Name);
      Compare(cc.Name, cpu, gpu, cc.Components == 4 ? 0.5 : 0.1);
    }
  }

  {
    struct ColorTypeCase
    {
      const char* Name;
      int Components;
      int Type;
      double Max;
      bool WithAlpha;
    };
    const ColorTypeCase cases[] = {
      { "la2-uint8", 2, VTK_UNSIGNED_CHAR, 255.0, false },
      { "rgb3-uint16", 3, VTK_UNSIGNED_SHORT, 65535.0, false },
      { "rgba4-uint16", 4, VTK_UNSIGNED_SHORT, 65535.0, true },
      { "rgb3-float", 3, VTK_FLOAT, 1.0, false },
      { "rgba4-float", 4, VTK_FLOAT, 1.0, true },
    };
    for (const auto& tc : cases)
    {
      auto volume =
        MakeColorVolume(64, 56, 32, 1.0, 1.0, 1.25, tc.Components, tc.WithAlpha, tc.Type);
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = 0.0;
      h.scalarMax = tc.Max;
      Scenario sc{ tc.Name, VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      h.prop->SetColorWindow(tc.Max);
      h.prop->SetColorLevel(tc.Max * 0.5);
      h.prop->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.5);
    }
  }

  {
    // Indexed lookup table with contiguous integer annotations; values outside
    // the annotated set use the lookup table's NaN color.
    auto volume = MakeScalarVolumeRange(64, 56, 32, 0.9, 0.9, 1.1, VTK_UNSIGNED_CHAR, 0, 6);
    vtkNew<vtkLookupTable> indexedLut;
    indexedLut->SetNumberOfTableValues(4);
    indexedLut->SetTableRange(0.0, 6.0);
    indexedLut->SetTableValue(0, 0.1, 0.2, 0.9, 1.0);
    indexedLut->SetTableValue(1, 0.9, 0.1, 0.2, 1.0);
    indexedLut->SetTableValue(2, 0.2, 0.9, 0.1, 1.0);
    indexedLut->SetTableValue(3, 0.8, 0.8, 0.2, 1.0);
    indexedLut->SetNanColor(0.5, 0.0, 0.5, 1.0);
    indexedLut->SetAnnotation(vtkVariant(1), "one");
    indexedLut->SetAnnotation(vtkVariant(2), "two");
    indexedLut->SetAnnotation(vtkVariant(4), "four");
    indexedLut->SetAnnotation(vtkVariant(5), "five");
    indexedLut->SetIndexedLookup(true);
    indexedLut->Build();
    Harness h;
    h.Init(volume, 256, 256);
    h.scalarMin = 0.0;
    h.scalarMax = 6.0;
    h.lut = indexedLut;
    Scenario sc{ "lut-indexed-annotations", VTK_IMAGE_SLAB_MAX, 0.0, true, true };
    h.Configure(sc);
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu, 0.2);
  }

  {
    // First-ever RGB render in interactive (screen-pixel off) mode.
    auto volume = MakeColorVolume(64, 56, 32, 1.0, 1.0, 1.25, 4, true);
    Harness h;
    h.Init(volume, 256, 256);
    h.scalarMin = 0.0;
    h.scalarMax = 255.0;
    Scenario sc{ "rgb-interactive-off-first-render", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
    h.Configure(sc);
    h.prop->SetColorWindow(255.0);
    h.prop->SetColorLevel(127.5);
    h.prop->Modified();
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    SetCpuMode(false);
    Capture gpu;
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Capture cpu;
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu, 0.5);
  }

  {
    // Label style: nearest interpolation + 256-entry discrete palette.
    auto volume = MakeScalarVolumeRange(64, 56, 32, 0.9, 0.9, 1.1, VTK_UNSIGNED_CHAR, 0, 15);
    vtkNew<vtkLookupTable> labelLut;
    labelLut->SetNumberOfTableValues(256);
    labelLut->SetTableRange(0.0, 15.0);
    for (int i = 0; i < 256; ++i)
    {
      double raw = 15.0 * i / 255.0;
      int id = static_cast<int>(raw + 0.5);
      if (id == 0)
      {
        labelLut->SetTableValue(i, 0.0, 0.0, 0.0, 0.0);
      }
      else
      {
        labelLut->SetTableValue(i, std::fmod(id * 0.27, 1.0), std::fmod(id * 0.53, 1.0),
          std::fmod(id * 0.81, 1.0), 1.0);
      }
    }
    labelLut->Build();
    Harness h;
    h.Init(volume, 256, 256);
    h.scalarMin = 0.0;
    h.scalarMax = 15.0;
    h.lut = labelLut;
    Scenario sc{ "label-nearest-palette", VTK_IMAGE_SLAB_MAX, 0.0, true, true };
    h.Configure(sc);
    vtkNew<vtkImageInterpolator> nearestInterpolator;
    nearestInterpolator->SetInterpolationModeToNearest();
    h.mapper->SetInterpolator(nearestInterpolator);
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu, 0.2);
  }

  {
    // First-ever render on a fresh mapper with interactive mode off.
    auto volume = MakeVolume(64, 56, 32, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "interactive-off-first-render", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    SetCpuMode(false);
    Capture gpu;
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Capture cpu;
    SetCpuMode(true);
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  {
    // Log LUT and explicit below/above range colors.
    auto volume = MakeScalarVolumeRange(64, 56, 32, 0.9, 0.9, 1.1, VTK_FLOAT, 1.0, 1000.0);
    {
      vtkSmartPointer<vtkLookupTable> logLut = MakeLut();
      logLut->SetTableRange(1.0, 1000.0);
      logLut->SetScaleToLog10();
      logLut->Build();
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = 1.0;
      h.scalarMax = 1000.0;
      h.lut = logLut;
      Scenario sc{ "lut-log-range", VTK_IMAGE_SLAB_MAX, 10.0, true, false };
      h.Configure(sc);
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
    {
      vtkSmartPointer<vtkLookupTable> rangeLut = MakeLut();
      rangeLut->SetTableRange(200.0, 800.0);
      rangeLut->SetBelowRangeColor(0.0, 1.0, 0.0, 1.0);
      rangeLut->SetAboveRangeColor(1.0, 0.0, 1.0, 1.0);
      rangeLut->UseBelowRangeColorOn();
      rangeLut->UseAboveRangeColorOn();
      rangeLut->Build();
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = 0.0;
      h.scalarMax = 1000.0;
      h.lut = rangeLut;
      Scenario sc{ "lut-below-above", VTK_IMAGE_SLAB_MAX, 10.0, true, false };
      h.Configure(sc);
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
    {
      vtkSmartPointer<vtkLookupTable> offLut = MakeLut();
      offLut->SetTableRange(0.0, 1000.0);
      offLut->Build();
      Harness h;
      h.Init(volume, 256, 256);
      h.scalarMin = 0.0;
      h.scalarMax = 1000.0;
      h.lut = offLut;
      Scenario sc{ "lut-property-range-override", VTK_IMAGE_SLAB_MAX, 10.0, true, false };
      h.Configure(sc);
      h.prop->UseLookupTableScalarRangeOff();
      h.prop->SetColorWindow(600.0);
      h.prop->SetColorLevel(500.0);
      h.prop->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
  }

  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "separate-window-level", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.mapper->SeparateWindowLevelOperationOn();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu);
  }

  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "clipping-planes", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    vtkNew<vtkPlane> plane1;
    plane1->SetOrigin(35.0, 30.0, 20.0);
    plane1->SetNormal(1.0, 0.2, 0.1);
    h.mapper->AddClippingPlane(plane1);
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu);
  }

  // 2D slice mode: explicit slice plane, SliceFacesCameraOff / SliceAtFocalPointOff.
  // This is the app's native 2D slice configuration (axial and oblique planes).
  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    struct Slice2DCase
    {
      const char* Name;
      double Normal[3];
      double Origin[3];
      bool InteractiveOff;
    };
    const Slice2DCase cases[] = {
      { "2d-axial-plane", { 0.0, 0.0, 1.0 }, { 35.5, 31.5, 24.0 }, false },
      { "2d-oblique-plane", { 0.32, 0.21, 0.92 }, { 35.5, 31.5, 24.0 }, false },
      { "2d-axial-interactive-off", { 0.0, 0.0, 1.0 }, { 35.5, 31.5, 24.0 }, true },
    };
    for (const auto& c : cases)
    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ c.Name, VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkPlane> plane;
      plane->SetOrigin(c.Origin);
      plane->SetNormal(c.Normal);
      h.mapper->SliceFacesCameraOff();
      h.mapper->SliceAtFocalPointOff();
      h.mapper->SetSlicePlane(plane);
      double n = std::sqrt(c.Normal[0] * c.Normal[0] + c.Normal[1] * c.Normal[1] +
        c.Normal[2] * c.Normal[2]);
      double pos[3] = { c.Origin[0] + c.Normal[0] / n * 600.0,
        c.Origin[1] + c.Normal[1] / n * 600.0, c.Origin[2] + c.Normal[2] / n * 600.0 };
      h.cam->ParallelProjectionOn();
      h.cam->SetFocalPoint(c.Origin);
      h.cam->SetPosition(pos);
      h.cam->SetViewUp(0.0, 1.0, 0.0);
      h.cam->SetParallelScale(40.0);
      h.ren->ResetCameraClippingRange();
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      if (c.InteractiveOff)
      {
        h.mapper->ResampleToScreenPixelsOff();
      }
      else
      {
        h.mapper->ResampleToScreenPixelsOn();
      }
      h.mapper->Modified();
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      if (c.InteractiveOff)
      {
        h.mapper->ResampleToScreenPixelsOff();
        h.mapper->Modified();
      }
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
  }

  {
    // Partial near/far camera clipping on an oblique explicit slice plane.
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    for (int interactiveOff = 0; interactiveOff <= 1; ++interactiveOff)
    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ interactiveOff ? "2d-oblique-near-far-clip-off" : "2d-oblique-near-far-clip",
        VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkPlane> plane;
      plane->SetOrigin(35.5, 31.5, 24.0);
      plane->SetNormal(0.32, 0.21, 0.92);
      h.mapper->SliceFacesCameraOff();
      h.mapper->SliceAtFocalPointOff();
      h.mapper->SetSlicePlane(plane);
      double dir[3] = { 0.32, -0.47, 0.82 };
      double n = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
      dir[0] /= n; dir[1] /= n; dir[2] /= n;
      h.cam->ParallelProjectionOn();
      h.cam->SetFocalPoint(35.5, 31.5, 24.0);
      h.cam->SetPosition(35.5 + dir[0] * 600.0, 31.5 + dir[1] * 600.0, 24.0 + dir[2] * 600.0);
      h.cam->SetViewUp(0.0, 1.0, 0.0);
      h.cam->SetParallelScale(40.0);
      h.cam->SetClippingRange(590.0, 610.0);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      if (interactiveOff)
      {
        h.mapper->ResampleToScreenPixelsOff();
        h.mapper->Modified();
      }
      RenderAndCapture(h.renWin, cpu);
      h.ren->ResetCameraClippingRange();
      h.cam->SetClippingRange(590.0, 610.0);
      SetCpuMode(false);
      if (interactiveOff)
      {
        h.mapper->ResampleToScreenPixelsOff();
        h.mapper->Modified();
      }
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
  }

  // 2D placed slices: the app shallow-copies the volume per slice and only
  // changes its origin (z-shift to the camera focal plane). Reuse the uploaded
  // 3D texture while updating origin/depth matrices for each slice.
  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "2d-placed-shifted-slices", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
    h.Configure(sc);
    const double center[3] = { 35.5, 31.5, 24.0 };
    double dir[3] = { 0.32, -0.47, 0.82 };
    double n = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    dir[0] /= n;
    dir[1] /= n;
    dir[2] /= n;
    h.cam->ParallelProjectionOn();
    h.cam->SetFocalPoint(center);
    h.cam->SetPosition(center[0] + dir[0] * 600.0, center[1] + dir[1] * 600.0,
      center[2] + dir[2] * 600.0);
    h.cam->SetViewUp(0.15, 0.85, 0.25);
    h.cam->SetParallelScale(40.0);
    h.ren->ResetCameraClippingRange();
    for (int s = 0; s < 3; ++s)
    {
      vtkNew<vtkImageData> shifted;
      shifted->ShallowCopy(volume);
      double o[3];
      volume->GetOrigin(o);
      shifted->SetOrigin(o[0], o[1], o[2] - (static_cast<double>(s) - 1.0) * 2.5);
      h.mapper->SetInputData(shifted);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu);
    }
  }

  // vtkColorTransferFunction: arbitrary non-indexed LUT baked to a 1D GPU
  // texture (global alpha applies once via the baked RGBA entries).
  {
    auto volume = MakeScalarVolumeRange(64, 56, 32, 0.9, 0.9, 1.1, VTK_FLOAT, 1.0, 1000.0);
    vtkNew<vtkColorTransferFunction> ctf;
    ctf->AddRGBPoint(100.0, 0.0, 0.0, 0.2);
    ctf->AddRGBPoint(350.0, 1.0, 0.0, 0.0);
    ctf->AddRGBPoint(650.0, 0.0, 1.0, 0.0);
    ctf->AddRGBPoint(900.0, 0.0, 0.0, 1.0);
    ctf->SetBelowRangeColor(0.0, 1.0, 0.0);
    ctf->SetUseBelowRangeColor(1);
    ctf->SetAboveRangeColor(1.0, 0.0, 1.0);
    ctf->SetUseAboveRangeColor(1);
    ctf->SetAlpha(0.8);
    Harness h;
    h.Init(volume, 256, 256);
    h.scalarMin = 1.0;
    h.scalarMax = 1000.0;
    Scenario sc{ "color-transfer-function", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.prop->SetLookupTable(ctf);
    h.prop->UseLookupTableScalarRangeOn();
    h.prop->Modified();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu, 0.2);
  }

  // Log-scale color transfer function (baked samples must be log-spaced).
  {
    auto volume = MakeScalarVolumeRange(64, 56, 32, 1.0, 1.0, 1.0, VTK_FLOAT, 1.0, 1000.0);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "ctf-log-scale", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
    h.Configure(sc);
    vtkNew<vtkColorTransferFunction> ctf;
    ctf->SetScaleToLog10();
    ctf->AddRGBPoint(1.0, 0.0, 0.0, 1.0);
    ctf->AddRGBPoint(10.0, 0.0, 1.0, 0.0);
    ctf->AddRGBPoint(100.0, 1.0, 0.0, 0.0);
    ctf->AddRGBPoint(1000.0, 1.0, 1.0, 1.0);
    h.prop->SetLookupTable(ctf);
    h.prop->UseLookupTableScalarRangeOn();
    h.prop->Modified();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu);
  }

  // Custom interpolator: a non-vtkImageInterpolator must stay on the CPU path
  // rather than silently sampling nearest/linear on the GPU.
  {
    auto volume = MakeVolume(64, 56, 32, 0.9, 0.9, 1.1);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "custom-bspline-interpolator-fallback", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    vtkNew<vtkImageBSplineInterpolator> bspline;
    h.mapper->SetInterpolator(bspline);
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    if (h.mapper->GetGPUUsedLastRender())
    {
      std::cout << "  GPU PATH USED FOR UNSUPPORTED INTERPOLATOR: " << sc.Name << std::endl;
      gFailed = true;
    }
    Compare(sc.Name, cpu, gpu, 0.2);
  }

  // AutoAdjustImageQuality defaults on; the GPU path must still render its
  // screen-resampled result (not fall back to the CPU interactive layout).
  {
    auto volume = MakeVolume(64, 56, 32, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "auto-adjust-quality-gpu", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.mapper->AutoAdjustImageQualityOn();
    h.mapper->ResampleToScreenPixelsOn();
    h.mapper->Modified();
    h.renWin->SetDesiredUpdateRate(10.0);
    Capture gpu;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Capture cpu;
    SetCpuMode(true);
    h.mapper->AutoAdjustImageQualityOff();
    h.mapper->ResampleToScreenPixelsOff();
    h.mapper->Modified();
    RenderAndCapture(h.renWin, cpu);
    Compare(sc.Name, cpu, gpu);
  }

  // vtkImageStack pass semantics: pass 0 no-op, pass 1 color-only, pass 2
  // depth-only. A colored background makes accidental color writes visible.
  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    h.ren->SetBackground(0.12, 0.18, 0.25);
    Scenario sc{ "stack-pass", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    const char* names[] = { "stack-pass0-matte-noop", "stack-pass1-color-only",
      "stack-pass2-depth-only" };
    for (int pass = 0; pass <= 2; ++pass)
    {
      h.slice->SetStackedImagePass(pass);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(false);
      if (pass == 2)
      {
        // Depth-only pass must leave the color buffer untouched. The CPU
        // reference (vtkMetalImageSliceMapper, used by the forced-CPU
        // vtkImageResliceMapper) has no color-write mask, so compare against
        // the background capture instead of that CPU path.
        h.slice->VisibilityOff();
        RenderAndCapture(h.renWin, cpu);
        h.slice->VisibilityOn();
        RenderAndCapture(h.renWin, gpu);
      }
      else
      {
        SetCpuMode(true);
        RenderAndCapture(h.renWin, cpu);
        SetCpuMode(false);
        RenderAndCapture(h.renWin, gpu);
      }
      h.RequireGPU(names[pass]);
      Compare(names[pass], cpu, gpu, 0.2);
    }
    h.slice->SetStackedImagePass(-1);
  }

  // Border and JumpToNearestSlice edge settings.
  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "border-on", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    h.mapper->BorderOn();
    h.mapper->Modified();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu, 0.2);
  }
  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    Harness h;
    h.Init(volume, 256, 256);
    Scenario sc{ "jump-to-nearest-slice", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
    h.Configure(sc);
    h.mapper->JumpToNearestSliceOn();
    h.mapper->Modified();
    h.cam->SetFocalPoint(35.5f, 31.5f, 25.9f);
    h.ren->ResetCameraClippingRange();
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    h.RequireGPU(sc.Name);
    Compare(sc.Name, cpu, gpu, 0.2);
  }

  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    const double center[3] = { 35.5, 31.5, 24.0 };

    auto makeAxes = [&](double angleZ, double angleX) {
      vtkNew<vtkMatrix4x4> matrix;
      vtkNew<vtkTransform> transform;
      transform->Translate(center[0], center[1], center[2]);
      transform->RotateZ(angleZ);
      transform->RotateX(angleX);
      transform->Translate(-center[0], -center[1], -center[2]);
      transform->GetMatrix(matrix);
      return matrix;
    };

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-axes-affine", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
      h.Configure(sc);
      vtkNew<vtkMatrix4x4> axes = makeAxes(14.0, 0.0);
      h.mapper->GetImageReslice()->SetResliceAxes(axes);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-transform-homogeneous", VTK_IMAGE_SLAB_MEAN, 10.0, false, false };
      h.Configure(sc);
      vtkNew<vtkTransform> transform;
      transform->Translate(center[0], center[1], center[2]);
      transform->RotateZ(-9.0);
      transform->RotateX(11.0);
      transform->Scale(0.95, 0.95, 0.95);
      transform->Translate(-center[0], -center[1], -center[2]);
      h.mapper->GetImageReslice()->SetResliceTransform(transform);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-axes-plus-homogeneous", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkMatrix4x4> axes = makeAxes(8.0, 5.0);
      vtkNew<vtkTransform> transform;
      transform->Translate(center[0], center[1], center[2]);
      transform->RotateY(13.0);
      transform->Translate(-center[0], -center[1], -center[2]);
      h.mapper->GetImageReslice()->SetResliceAxes(axes);
      h.mapper->GetImageReslice()->SetResliceTransform(transform);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-axes-perspective", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkMatrix4x4> axes;
      axes->Identity();
      axes->SetElement(3, 2, 0.01);
      h.mapper->GetImageReslice()->SetResliceAxes(axes);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-transform-nonlinear", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      auto makeTps = []() {
        vtkSmartPointer<vtkPoints> source = vtkSmartPointer<vtkPoints>::New();
        source->InsertNextPoint(12.0, 10.0, 8.0);
        source->InsertNextPoint(60.0, 10.0, 8.0);
        source->InsertNextPoint(12.0, 54.0, 8.0);
        source->InsertNextPoint(12.0, 10.0, 40.0);
        source->InsertNextPoint(60.0, 54.0, 8.0);
        source->InsertNextPoint(60.0, 10.0, 40.0);
        source->InsertNextPoint(12.0, 54.0, 40.0);
        source->InsertNextPoint(60.0, 54.0, 40.0);
        vtkSmartPointer<vtkPoints> target = vtkSmartPointer<vtkPoints>::New();
        for (vtkIdType i = 0; i < source->GetNumberOfPoints(); ++i)
        {
          double p[3];
          source->GetPoint(i, p);
          target->InsertNextPoint(p[0] + 2.0 * std::sin(p[1] * 0.07),
            p[1] + 1.5 * std::cos(p[2] * 0.11), p[2] + 1.0 * std::sin(p[0] * 0.09));
        }
        vtkSmartPointer<vtkThinPlateSplineTransform> tps =
          vtkSmartPointer<vtkThinPlateSplineTransform>::New();
        tps->SetBasisToR();
        tps->SetSourceLandmarks(source);
        tps->SetTargetLandmarks(target);
        return tps;
      };
      h.mapper->GetImageReslice()->SetResliceTransform(makeTps());
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-transform-nonlinear-slab", VTK_IMAGE_SLAB_MEAN, 10.0, false, false };
      h.Configure(sc);
      vtkNew<vtkPoints> source;
      source->InsertNextPoint(12.0, 10.0, 8.0);
      source->InsertNextPoint(60.0, 10.0, 8.0);
      source->InsertNextPoint(12.0, 54.0, 8.0);
      source->InsertNextPoint(12.0, 10.0, 40.0);
      source->InsertNextPoint(60.0, 54.0, 8.0);
      source->InsertNextPoint(60.0, 10.0, 40.0);
      source->InsertNextPoint(12.0, 54.0, 40.0);
      source->InsertNextPoint(60.0, 54.0, 40.0);
      vtkNew<vtkPoints> target;
      for (vtkIdType i = 0; i < source->GetNumberOfPoints(); ++i)
      {
        double p[3];
        source->GetPoint(i, p);
        target->InsertNextPoint(p[0] + 2.0 * std::sin(p[1] * 0.07),
          p[1] + 1.5 * std::cos(p[2] * 0.11), p[2] + 1.0 * std::sin(p[0] * 0.09));
      }
      vtkNew<vtkThinPlateSplineTransform> tps;
      tps->SetBasisToR();
      tps->SetSourceLandmarks(source);
      tps->SetTargetLandmarks(target);
      h.mapper->GetImageReslice()->SetResliceTransform(tps);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-axes-nonlinear", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkMatrix4x4> axes = makeAxes(9.0, 4.0);
      vtkNew<vtkPoints> source;
      source->InsertNextPoint(12.0, 10.0, 8.0);
      source->InsertNextPoint(60.0, 10.0, 8.0);
      source->InsertNextPoint(12.0, 54.0, 8.0);
      source->InsertNextPoint(12.0, 10.0, 40.0);
      source->InsertNextPoint(60.0, 54.0, 8.0);
      source->InsertNextPoint(60.0, 10.0, 40.0);
      source->InsertNextPoint(12.0, 54.0, 40.0);
      source->InsertNextPoint(60.0, 54.0, 40.0);
      vtkNew<vtkPoints> target;
      for (vtkIdType i = 0; i < source->GetNumberOfPoints(); ++i)
      {
        double p[3];
        source->GetPoint(i, p);
        target->InsertNextPoint(p[0] + 2.0 * std::sin(p[1] * 0.07),
          p[1] + 1.5 * std::cos(p[2] * 0.11), p[2] + 1.0 * std::sin(p[0] * 0.09));
      }
      vtkNew<vtkThinPlateSplineTransform> tps;
      tps->SetBasisToR();
      tps->SetSourceLandmarks(source);
      tps->SetTargetLandmarks(target);
      h.mapper->GetImageReslice()->SetResliceAxes(axes);
      h.mapper->GetImageReslice()->SetResliceTransform(tps);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }

    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "reslice-transform-nonlinear-perspective-axes-fallback",
        VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkMatrix4x4> axes;
      axes->Identity();
      axes->SetElement(3, 2, 0.01);
      vtkNew<vtkPoints> source;
      source->InsertNextPoint(12.0, 10.0, 8.0);
      source->InsertNextPoint(60.0, 10.0, 8.0);
      source->InsertNextPoint(12.0, 54.0, 8.0);
      source->InsertNextPoint(12.0, 10.0, 40.0);
      source->InsertNextPoint(60.0, 54.0, 8.0);
      source->InsertNextPoint(60.0, 10.0, 40.0);
      source->InsertNextPoint(12.0, 54.0, 40.0);
      source->InsertNextPoint(60.0, 54.0, 40.0);
      vtkNew<vtkPoints> target;
      for (vtkIdType i = 0; i < source->GetNumberOfPoints(); ++i)
      {
        double p[3];
        source->GetPoint(i, p);
        target->InsertNextPoint(p[0] + 2.0 * std::sin(p[1] * 0.07),
          p[1] + 1.5 * std::cos(p[2] * 0.11), p[2] + 1.0 * std::sin(p[0] * 0.09));
      }
      vtkNew<vtkThinPlateSplineTransform> tps;
      tps->SetBasisToR();
      tps->SetSourceLandmarks(source);
      tps->SetTargetLandmarks(target);
      h.mapper->GetImageReslice()->SetResliceAxes(axes);
      h.mapper->GetImageReslice()->SetResliceTransform(tps);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      if (h.mapper->GetGPUUsedLastRender())
      {
        std::cout << "  GPU PATH UNEXPECTEDLY USED: " << sc.Name << std::endl;
        gFailed = true;
      }
      Compare(sc.Name, cpu, gpu);
    }
  }

  {
    auto volume = MakeVolume(72, 64, 40, 1.0, 1.0, 1.25);
    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "slab-slice-spacing-fraction", VTK_IMAGE_SLAB_MEAN, 10.0, false, false };
      h.Configure(sc);
      h.mapper->GetImageReslice()->SetSlabSliceSpacingFraction(0.5);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }
    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "border-wrap", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      h.mapper->BorderOn();
      h.mapper->GetImageReslice()->SetWrap(1);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }
    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "border-mirror", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      h.mapper->BorderOn();
      h.mapper->GetImageReslice()->SetMirror(1);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      h.RequireGPU(sc.Name);
      Compare(sc.Name, cpu, gpu, 0.2);
    }
    {
      Harness h;
      h.Init(volume, 256, 256);
      Scenario sc{ "stencil-fallback", VTK_IMAGE_SLAB_MAX, 0.0, false, false };
      h.Configure(sc);
      vtkNew<vtkImageStencilData> stencil;
      stencil->SetExtent(0, 71, 0, 63, 0, 39);
      stencil->AllocateExtents();
      stencil->Fill();
      h.mapper->GetImageReslice()->SetStencilData(stencil);
      h.mapper->Modified();
      Capture cpu, gpu;
      SetCpuMode(true);
      RenderAndCapture(h.renWin, cpu);
      SetCpuMode(false);
      RenderAndCapture(h.renWin, gpu);
      if (h.mapper->GetGPUUsedLastRender())
      {
        std::cout << "  GPU PATH USED FOR STENCIL: " << sc.Name << std::endl;
        gFailed = true;
      }
      Compare(sc.Name, cpu, gpu, 0.2);
    }
  }

  // Benchmark: larger volume, 1024x1024, 10mm MIP.
  auto benchVol = MakeVolume(256, 256, 160, 0.8, 0.8, 1.0);
  {
    Harness h;
    h.Init(benchVol, 1024, 1024);
    Scenario sc{ "bench-mip-10mm", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    Capture warm;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, warm);
    double gpuMs = h.Bench(10);
    SetCpuMode(true);
    RenderAndCapture(h.renWin, warm);
    double cpuMs = h.Bench(3);
    SetCpuMode(false);
    std::cout << "bench(" << sc.Name << " 1024x1024): cpu=" << cpuMs << " ms gpu=" << gpuMs
              << " ms speedup=" << (cpuMs / gpuMs) << "x" << std::endl;
  }
  // Texture-format parity + throughput on the bench-sized volume.
  struct TypedCase { const char* Name; int Type; };
  const TypedCase typed[] = {
    { "float32", VTK_FLOAT },
    { "uint16", VTK_UNSIGNED_SHORT },
    { "uint8", VTK_UNSIGNED_CHAR },
  };
  for (const auto& tc : typed)
  {
    auto vol = MakeVolumeTyped(256, 256, 160, 0.8, 0.8, 1.0, tc.Type);
    Harness h;
    h.Init(vol, 1024, 1024);
    Scenario sc{ tc.Name, VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    Capture cpu, gpu;
    SetCpuMode(true);
    RenderAndCapture(h.renWin, cpu);
    SetCpuMode(false);
    RenderAndCapture(h.renWin, gpu);
    Compare(tc.Name, cpu, gpu);
    SetCpuMode(true);
    double cpuMs = h.Bench(3);
    SetCpuMode(false);
    double gpuMs = h.Bench(10);
    std::cout << "bench(" << tc.Name << " 1024x1024 mip10): cpu=" << cpuMs
              << " ms gpu=" << gpuMs << " ms speedup=" << (cpuMs / gpuMs) << "x" << std::endl;
  }
  // Realistic MPR scale approximation: 512x512x160 input, 2048x1536 output,
  // 10 mm sagittal slab (~14 samples). Compare float (app primary volume)
  // against uint16 (proposed compact texture).
  {
    auto realFloat = MakeVolumeTyped(512, 512, 160, 0.8, 0.8, 0.8, VTK_FLOAT);
    Harness h;
    h.Init(realFloat, 2048, 1536);
    Scenario sc{ "real-2048x1536-float32", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    Capture warm;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, warm);
    double gpuMs = h.Bench(5);
    SetCpuMode(true);
    RenderAndCapture(h.renWin, warm);
    double cpuMs = h.Bench(1);
    SetCpuMode(false);
    std::cout << "real(float32 2048x1536 mip10): cpu=" << cpuMs << " ms gpu=" << gpuMs
              << " ms speedup=" << (cpuMs / gpuMs) << "x" << std::endl;
  }
  {
    auto realU16 = MakeVolumeTyped(512, 512, 160, 0.8, 0.8, 0.8, VTK_UNSIGNED_SHORT);
    Harness h;
    h.Init(realU16, 2048, 1536);
    Scenario sc{ "real-2048x1536-uint16", VTK_IMAGE_SLAB_MAX, 10.0, false, false };
    h.Configure(sc);
    Capture warm;
    SetCpuMode(false);
    RenderAndCapture(h.renWin, warm);
    double gpuMs = h.Bench(5);
    SetCpuMode(true);
    RenderAndCapture(h.renWin, warm);
    double cpuMs = h.Bench(1);
    SetCpuMode(false);
    std::cout << "real(uint16 2048x1536 mip10): cpu=" << cpuMs << " ms gpu=" << gpuMs
              << " ms speedup=" << (cpuMs / gpuMs) << "x" << std::endl;
  }
  SetCpuMode(false);
  return gFailed ? EXIT_FAILURE : 0;
}
