// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkMetalImageResliceMapper.h"

#include "vtkMetalCamera.h"
#include "vtkMetalMRC.h"
#include "vtkMetalRenderWindow.h"

#include "vtkAbstractTransform.h"
#include "vtkAlgorithm.h"
#include "vtkAlgorithmOutput.h"
#include "vtkCamera.h"
#include "vtkColorTransferFunction.h"
#include "vtkDataArray.h"
#include "vtkImageData.h"
#include "vtkImageInterpolator.h"
#include "vtkImageReslice.h"
#include "vtkImageSliceMapper.h"
#include "vtkImageProperty.h"
#include "vtkHomogeneousTransform.h"
#include "vtkImageResliceToColors.h"
#include "vtkImageSlice.h"
#include "vtkNew.h"
#include "vtkMatrix3x3.h"
#include "vtkMatrix4x4.h"
#include "vtkMath.h"
#include "vtkPoints.h"
#include "vtkObjectFactory.h"
#include "vtkOverrideAttribute.h"
#include "vtkPlane.h"
#include "vtkPlaneCollection.h"
#include "vtkPointData.h"
#include "vtkRenderWindow.h"
#include "vtkRenderer.h"
#include "vtkScalarsToColors.h"
#include "vtkLookupTable.h"
#include "vtkVariant.h"

#import <Metal/Metal.h>
#include <simd/simd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

VTK_ABI_NAMESPACE_BEGIN

namespace
{
// Must match MPRResliceUniforms in MetalShaders.metal.
struct MPRResliceClipPlanes
{
  simd_float4 planes[6];
  int32_t numClipPlanes;
  int32_t pad[3];
};

struct MPRReslicePass2Vertex
{
  simd_float4 position;
  simd_float2 texCoord;
  simd_float2 outIdx;
};

struct MPRResliceUniforms
{
  simd_float4x4 outputToInput;
  simd_float4x4 outputIndexToClip;
  simd_float4 slabStep;    // xyzw: input-index z-axis (includes output spacing[2] and fraction)
  simd_float4 volumeDims;  // xyz: dims, w unused
  simd_float4 params;      // x: slabCount, y: slabMode (0 min,1 max,2 mean,3 sum), z: trapezoid, w: scalarScale
  simd_float4 sampling;    // x: nearest (0 linear,1 nearest), y: border tolerance, z: scalarBias, w: opacity
  simd_float4 textureInfo; // x: texture-to-scalar scale; y: scalar shift; zw unused
  simd_float4 lutInfo;     // x: mode (0 default gray,1 vtkLookupTable), y: rangeMin, z: rangeMax, w: lutAlpha
  simd_float4 lutInfo2;    // x: numColors, y: useBelow, z: logScale, w: unused
  simd_float4 lutBelow;    // rgba 0..1
  simd_float4 lutAbove;    // rgba 0..1
  simd_float4 viewportInfo; // x,y: renderer viewport origin in drawable px; z,w: viewport size
  simd_float4 outputInfo;   // x: outXSize, y: outYSize, z: flipY, w: border mode
  simd_float4 quadInfo;     // x: pass-1 prepass flag, y: off-screen separate-result background flag, z: fast affine clamp sample
  simd_float4 textureInfo2; // xyz: input extent minimum, w: number of scalar components
  simd_float4 lutInfo3;     // x: indexed lookup minimum annotation value
  simd_float4 warpScale;    // xyz: pre-transform physical -> warp texture scale; w: enabled
  simd_float4 warpOffset;   // xyz: warp texture offset
  MPRResliceClipPlanes clipPlanes;
};

static_assert(sizeof(MPRResliceClipPlanes) == 112, "MPRResliceClipPlanes layout mismatch");
static_assert(sizeof(MPRResliceUniforms) % 16 == 0, "MPRResliceUniforms must be 16-byte aligned");

bool IsSupportedScalarType(int scalarType)
{
  switch (scalarType)
  {
    case VTK_UNSIGNED_CHAR:
    case VTK_CHAR:
    case VTK_SIGNED_CHAR:
    case VTK_UNSIGNED_SHORT:
    case VTK_SHORT:
    case VTK_UNSIGNED_INT:
    case VTK_INT:
    case VTK_FLOAT:
    case VTK_DOUBLE:
      return true;
    default:
      return false;
  }
}

bool IsMultiComponentVectorMode(vtkScalarsToColors* lut, int components)
{
  if (!lut)
  {
    return false;
  }
  if (lut->GetVectorMode() != vtkScalarsToColors::RGBCOLORS ||
    lut->GetVectorComponent() != 0)
  {
    return false;
  }
  const int vectorSize = lut->GetVectorSize();
  return (vectorSize <= 0 || vectorSize >= components);
}

bool ValidateIndexedLookupTable(vtkLookupTable* table, int& minValue, int& denseWidth)
{
  if (!table || !table->GetIndexedLookup() || table->GetNumberOfColors() <= 0)
  {
    return false;
  }
  const vtkIdType count = table->GetNumberOfAnnotatedValues();
  if (count <= 0 || count > 4096)
  {
    return false;
  }
  int lo = 0, hi = 0;
  bool first = true;
  for (vtkIdType i = 0; i < count; ++i)
  {
    vtkVariant value = table->GetAnnotatedValue(i);
    if (!value.IsNumeric())
    {
      return false;
    }
    bool valid = false;
    const double d = value.ToDouble(&valid);
    if (!valid || !std::isfinite(d))
    {
      return false;
    }
    const double rounded = std::round(d);
    if (std::abs(d - rounded) > 1e-9)
    {
      return false;
    }
    if (rounded < -1048576.0 || rounded > 1048576.0)
    {
      return false;
    }
    const int iv = static_cast<int>(rounded);
    if (first)
    {
      lo = hi = iv;
      first = false;
    }
    else
    {
      lo = std::min(lo, iv);
      hi = std::max(hi, iv);
    }
  }
  if (first || (hi - lo + 1) > 4096)
  {
    return false;
  }
  minValue = lo;
  denseWidth = hi - lo + 1;
  return true;
}

float Clamp01(double v)
{
  return static_cast<float>(v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v));
}

void CopyVTKToSimdColumnMajor(vtkMatrix4x4* m, simd_float4x4& out)
{
  for (int c = 0; c < 4; ++c)
  {
    for (int r = 0; r < 4; ++r)
    {
      out.columns[c][r] = static_cast<float>(m->GetElement(r, c));
    }
  }
}

simd_float4x4 MultiplySimd(const simd_float4x4& a, const simd_float4x4& b)
{
  return simd_mul(a, b);
}

// Composite vtk transforms: result = A * B in column-vector convention.
void MultiplyVTK(const vtkMatrix4x4* a, const vtkMatrix4x4* b, vtkMatrix4x4* out)
{
  double tmp[4][4];
  for (int i = 0; i < 4; ++i)
  {
    for (int j = 0; j < 4; ++j)
    {
      double sum = 0.0;
      for (int k = 0; k < 4; ++k)
      {
        sum += a->GetElement(i, k) * b->GetElement(k, j);
      }
      tmp[i][j] = sum;
    }
  }
  for (int i = 0; i < 4; ++i)
  {
    for (int j = 0; j < 4; ++j)
    {
      out->SetElement(i, j, tmp[i][j]);
    }
  }
}

bool IsIdentity3x3(const double d[9])
{
  const double id[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
  for (int i = 0; i < 9; ++i)
  {
    if (std::abs(d[i] - id[i]) > 1e-12)
    {
      return false;
    }
  }
  return true;
}

bool IsFiniteTransformMatrix(const vtkMatrix4x4* m)
{
  for (int r = 0; r < 4; ++r)
  {
    for (int c = 0; c < 4; ++c)
    {
      if (!std::isfinite(m->GetElement(r, c)))
      {
        return false;
      }
    }
  }
  return m->GetElement(3, 0) != 0.0 || m->GetElement(3, 1) != 0.0 ||
    m->GetElement(3, 2) != 0.0 || m->GetElement(3, 3) != 0.0;
}

bool IsFiniteAffineMatrix(const vtkMatrix4x4* m)
{
  return IsFiniteTransformMatrix(m) && m->GetElement(3, 0) == 0.0 &&
    m->GetElement(3, 1) == 0.0 && m->GetElement(3, 2) == 0.0 &&
    m->GetElement(3, 3) == 1.0;
}

bool BuildAffineAxesMatrix(vtkImageReslice* reslice, vtkMatrix4x4* out)
{
  out->Identity();
  if (vtkMatrix4x4* axes = reslice->GetResliceAxes())
  {
    if (!IsFiniteAffineMatrix(axes))
    {
      return false;
    }
    out->DeepCopy(axes);
  }
  return true;
}

bool BuildResliceTransformMatrix(vtkImageReslice* reslice, vtkMatrix4x4* out)
{
  out->Identity();
  if (vtkMatrix4x4* axes = reslice->GetResliceAxes())
  {
    if (!IsFiniteTransformMatrix(axes))
    {
      return false;
    }
    out->DeepCopy(axes);
  }
  if (vtkAbstractTransform* transform = reslice->GetResliceTransform())
  {
    vtkHomogeneousTransform* homogeneous = vtkHomogeneousTransform::SafeDownCast(transform);
    if (!homogeneous)
    {
      return false;
    }
    vtkMatrix4x4* transformMatrix = homogeneous->GetMatrix();
    if (!IsFiniteTransformMatrix(transformMatrix))
    {
      return false;
    }
    vtkNew<vtkMatrix4x4> combined;
    MultiplyVTK(transformMatrix, out, combined);
    out->DeepCopy(combined);
  }
  return true;
}

bool ReadLUTColor(const double rgba[4], simd_float4& out)
{
  out = simd_make_float4(
    Clamp01(rgba[0]), Clamp01(rgba[1]), Clamp01(rgba[2]), Clamp01(rgba[3]));
  return true;
}

template <typename T>
void ExpandToRGBA8(
  const T* src, unsigned char* dst, size_t voxels, int components, unsigned char fillAlpha)
{
  for (size_t i = 0; i < voxels; ++i)
  {
    const T* s = src + i * static_cast<size_t>(components);
    unsigned char* d = dst + i * 4;
    d[0] = static_cast<unsigned char>(s[0]);
    d[1] = components > 1 ? static_cast<unsigned char>(s[1]) : 0;
    d[2] = components > 2 ? static_cast<unsigned char>(s[2]) : 0;
    d[3] = components > 3 ? static_cast<unsigned char>(s[3]) : fillAlpha;
  }
}

template <typename T>
void ExpandToRGBA16(
  const T* src, unsigned short* dst, size_t voxels, int components, unsigned short fillAlpha)
{
  for (size_t i = 0; i < voxels; ++i)
  {
    const T* s = src + i * static_cast<size_t>(components);
    unsigned short* d = dst + i * 4;
    d[0] = static_cast<unsigned short>(s[0]);
    d[1] = components > 1 ? static_cast<unsigned short>(s[1]) : 0;
    d[2] = components > 2 ? static_cast<unsigned short>(s[2]) : 0;
    d[3] = components > 3 ? static_cast<unsigned short>(s[3]) : fillAlpha;
  }
}

template <typename T>
void ExpandToRGBAFloat(
  const T* src, float* dst, size_t voxels, int components)
{
  for (size_t i = 0; i < voxels; ++i)
  {
    const T* s = src + i * static_cast<size_t>(components);
    float* d = dst + i * 4;
    d[0] = static_cast<float>(s[0]);
    d[1] = components > 1 ? static_cast<float>(s[1]) : 0.0f;
    d[2] = components > 2 ? static_cast<float>(s[2]) : 0.0f;
    d[3] = components > 3 ? static_cast<float>(s[3]) : 1.0f;
  }
}
} // namespace

//------------------------------------------------------------------------------
class vtkMetalImageResliceMapper::vtkInternals
{
public:
  id<MTLTexture> VolumeTexture = nil;
  id<MTLTexture> LutTexture = nil;
  id<MTLSamplerState> LinearSampler = nil;
  id<MTLSamplerState> NearestSampler = nil;
  id<MTLSamplerState> LinearRepeatSampler = nil;
  id<MTLSamplerState> NearestRepeatSampler = nil;
  id<MTLRenderPipelineState> Pipeline = nil;
  id<MTLRenderPipelineState> DepthOnlyPipeline = nil;
  id<MTLRenderPipelineState> FastPipeline[4] = { nil, nil, nil, nil };
  id<MTLRenderPipelineState> FastDepthOnlyPipeline[4] = { nil, nil, nil, nil };
  id<MTLRenderPipelineState> QuadPipeline = nil;
  id<MTLRenderPipelineState> QuadDepthOnlyPipeline = nil;
  id<MTLRenderPipelineState> ResamplePipeline = nil;
  id<MTLTexture> ResampleTexture = nil;
  id<MTLTexture> ResampleDepthTexture = nil;
  id<MTLBuffer> UniformBuffer = nil;
  id<MTLBuffer> ResampleUniformBuffer = nil;
  id<MTLBuffer> Pass2VertexBuffer = nil;
  int PipelineSampleCount = 0;
  int DepthOnlyPipelineSampleCount = 0;
  int FastPipelineSampleCount[4] = { 0, 0, 0, 0 };
  int FastDepthOnlyPipelineSampleCount[4] = { 0, 0, 0, 0 };
  int QuadPipelineSampleCount = 0;
  int QuadDepthOnlyPipelineSampleCount = 0;
  int ResampleTextureWidth = 0;
  int ResampleTextureHeight = 0;
  id<MTLDepthStencilState> OpaqueDepthState = nil;
  id<MTLDepthStencilState> ReadOnlyDepthState = nil;

  vtkDataArray* CachedScalarArray = nullptr;
  vtkMTimeType CachedScalarMTime = 0;
  int CachedDims[3] = { 0, 0, 0 };
  int CachedScalarType = -1;
  int CachedScalarComponents = 0;
  void* CachedScalarPointer = nullptr;
  MTLPixelFormat VolumeTextureFormat = MTLPixelFormatInvalid;
  float ScalarBias = 0.0f;
  float ScalarScale = 1.0f;
  std::vector<unsigned char> StagingU8;
  std::vector<unsigned short> StagingU16;
  std::vector<float> StagingFloat;
  struct StagingSlot
  {
    id<MTLBuffer> Buffer = nil;
    id<MTLCommandBuffer> Command = nil;
    NSUInteger Capacity = 0;
  };
  StagingSlot StagingRing[3];
  int NextStagingSlot = 0;

  vtkScalarsToColors* CachedLut = nullptr;
  vtkMTimeType CachedLutMTime = 0;
  int CachedLutColors = 0;
  int CachedLutMode = 0;
  int CachedLutDenseWidth = 0;
  int CachedLutIndexedMin = 0;

  id<MTLTexture> WarpTexture = nil;
  bool WarpTextureIsPlaceholder = true;
  vtkAbstractTransform* CachedWarpTransform = nullptr;
  vtkMTimeType CachedWarpTransformMTime = 0;
  vtkMTimeType CachedWarpInputMTime = 0;
  double CachedWarpAxes[16] = {};
  double CachedWarpInMatrix[16] = {};
  int CachedWarpResolution[3] = { 0, 0, 0 };
  float WarpScale[3] = { 0.0f, 0.0f, 0.0f };
  float WarpOffset[3] = { 0.0f, 0.0f, 0.0f };

  bool EnsureWarpTexture(id<MTLDevice> device, id<MTLCommandQueue> queue,
    vtkAbstractTransform* transform, vtkImageData* input, const vtkMatrix4x4* axesMatrix,
    const vtkMatrix4x4* inMatrix)
  {
    if (!device || !queue || !transform || !input || !axesMatrix || !inMatrix)
    {
      return false;
    }
    const vtkMTimeType transformMTime = transform->GetMTime();
    const vtkMTimeType inputMTime = input->GetMTime();
    const double* axesData = axesMatrix->GetData();
    const double* inMatrixData = inMatrix->GetData();
    if (this->WarpTexture && !this->WarpTextureIsPlaceholder &&
      this->CachedWarpTransform == transform &&
      this->CachedWarpTransformMTime == transformMTime &&
      this->CachedWarpInputMTime == inputMTime &&
      std::memcmp(this->CachedWarpAxes, axesData, sizeof(this->CachedWarpAxes)) == 0 &&
      std::memcmp(this->CachedWarpInMatrix, inMatrixData, sizeof(this->CachedWarpInMatrix)) == 0)
    {
      return true;
    }

    double bounds[6];
    input->GetBounds(bounds);
    double domainMin[3] = { VTK_DOUBLE_MAX, VTK_DOUBLE_MAX, VTK_DOUBLE_MAX };
    double domainMax[3] = { -VTK_DOUBLE_MAX, -VTK_DOUBLE_MAX, -VTK_DOUBLE_MAX };
    for (int c = 0; c < 8; ++c)
    {
      double p[3] = { (c & 1) ? bounds[1] : bounds[0], (c & 2) ? bounds[3] : bounds[2],
        (c & 4) ? bounds[5] : bounds[4] };
      double q[3];
      for (int r = 0; r < 3; ++r)
      {
        q[r] = axesMatrix->GetElement(r, 0) * p[0] + axesMatrix->GetElement(r, 1) * p[1] +
          axesMatrix->GetElement(r, 2) * p[2] + axesMatrix->GetElement(r, 3);
      }
      for (int r = 0; r < 3; ++r)
      {
        domainMin[r] = std::min(domainMin[r], q[r]);
        domainMax[r] = std::max(domainMax[r], q[r]);
      }
    }
    int dims[3];
    input->GetDimensions(dims);
    int res[3];
    int envRes = 0;
    if (const char* env = std::getenv("VTK_METAL_RESLICE_WARP_RESOLUTION"))
    {
      envRes = std::atoi(env);
    }
    for (int i = 0; i < 3; ++i)
    {
      const double span = domainMax[i] - domainMin[i];
      const double margin = (span > 0.0) ? 0.25 * span : 1.0;
      domainMin[i] -= margin;
      domainMax[i] += margin;
      if (envRes > 0)
      {
        res[i] = std::max(2, std::min(256, envRes));
      }
      else if (dims[i] <= 1)
      {
        res[i] = 1;
      }
      else
      {
        res[i] = std::min(128, std::max(96, dims[i]));
      }
    }

    const size_t count =
      static_cast<size_t>(res[0]) * static_cast<size_t>(res[1]) * static_cast<size_t>(res[2]);
    std::vector<float> data(count * 4, 0.0f);
    transform->Update();
    for (int k = 0; k < res[2]; ++k)
    {
      const double pz = (res[2] > 1)
        ? domainMin[2] + (domainMax[2] - domainMin[2]) * k / (res[2] - 1)
        : domainMin[2];
      for (int j = 0; j < res[1]; ++j)
      {
        const double py = (res[1] > 1)
          ? domainMin[1] + (domainMax[1] - domainMin[1]) * j / (res[1] - 1)
          : domainMin[1];
        for (int i = 0; i < res[0]; ++i)
        {
          const double px = (res[0] > 1)
            ? domainMin[0] + (domainMax[0] - domainMin[0]) * i / (res[0] - 1)
            : domainMin[0];
          double pIn[3] = { px, py, pz };
          double pOut[3] = { 0.0, 0.0, 0.0 };
          transform->TransformPoint(pIn, pOut);
          const double ix = inMatrixData[0] * pOut[0] + inMatrixData[4] * pOut[1] +
            inMatrixData[8] * pOut[2] + inMatrixData[12];
          const double iy = inMatrixData[1] * pOut[0] + inMatrixData[5] * pOut[1] +
            inMatrixData[9] * pOut[2] + inMatrixData[13];
          const double iz = inMatrixData[2] * pOut[0] + inMatrixData[6] * pOut[1] +
            inMatrixData[10] * pOut[2] + inMatrixData[14];
          float* dst = &data[((static_cast<size_t>(k) * res[1] + j) * res[0] + i) * 4];
          dst[0] = static_cast<float>(ix);
          dst[1] = static_cast<float>(iy);
          dst[2] = static_cast<float>(iz);
          dst[3] = 1.0f;
        }
      }
    }

    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatRGBA32Float;
    desc.width = static_cast<NSUInteger>(res[0]);
    desc.height = static_cast<NSUInteger>(res[1]);
    desc.depth = static_cast<NSUInteger>(res[2]);
    desc.mipmapLevelCount = 1;
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    desc.allowGPUOptimizedContents = YES;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    [desc release];
    if (!tex)
    {
      return false;
    }
    const NSUInteger rowBytes = static_cast<NSUInteger>(res[0]) * 16;
    const NSUInteger imageBytes = rowBytes * static_cast<NSUInteger>(res[1]);
    const NSUInteger totalBytes = imageBytes * static_cast<NSUInteger>(res[2]);
    id<MTLBuffer> staging =
      [device newBufferWithBytes:data.data() length:totalBytes options:MTLResourceStorageModeShared];
    if (!staging)
    {
      [tex release];
      return false;
    }
    id<MTLCommandBuffer> uploadCmd = [queue commandBuffer];
    if (!uploadCmd)
    {
      [staging release];
      [tex release];
      return false;
    }
    id<MTLBlitCommandEncoder> blit = [uploadCmd blitCommandEncoder];
    if (!blit)
    {
      [uploadCmd commit];
      [staging release];
      [tex release];
      return false;
    }
    [blit copyFromBuffer:staging
             sourceOffset:0
      sourceBytesPerRow:rowBytes
    sourceBytesPerImage:imageBytes
             sourceSize:MTLSizeMake(static_cast<NSUInteger>(res[0]),
               static_cast<NSUInteger>(res[1]), static_cast<NSUInteger>(res[2]))
              toTexture:tex
       destinationSlice:0
       destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    [uploadCmd commit];
    [staging release];

    vtkMetalMRC::ReleaseAndNil(this->WarpTexture);
    this->WarpTexture = tex;
    this->WarpTextureIsPlaceholder = false;
    this->CachedWarpTransform = transform;
    this->CachedWarpTransformMTime = transformMTime;
    this->CachedWarpInputMTime = inputMTime;
    std::memcpy(this->CachedWarpAxes, axesData, sizeof(this->CachedWarpAxes));
    std::memcpy(this->CachedWarpInMatrix, inMatrixData, sizeof(this->CachedWarpInMatrix));
    std::memcpy(this->CachedWarpResolution, res, sizeof(this->CachedWarpResolution));
    for (int i = 0; i < 3; ++i)
    {
      const double span = domainMax[i] - domainMin[i];
      if (res[i] > 1 && span > 0.0)
      {
        const double scale = (1.0 - 1.0 / res[i]) / span;
        this->WarpScale[i] = static_cast<float>(scale);
        this->WarpOffset[i] = static_cast<float>(0.5 / res[i] - domainMin[i] * scale);
      }
      else
      {
        this->WarpScale[i] = 0.0f;
        this->WarpOffset[i] = 0.5f;
      }
    }
    return true;
  }

  void EnsureDepthStates(id<MTLDevice> device)
  {
    if (this->OpaqueDepthState && this->ReadOnlyDepthState)
    {
      return;
    }
    @autoreleasepool
    {
      if (!this->OpaqueDepthState)
      {
        MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
        desc.depthCompareFunction = MTLCompareFunctionLessEqual;
        desc.depthWriteEnabled = YES;
        this->OpaqueDepthState = [device newDepthStencilStateWithDescriptor:desc];
        [desc release];
      }
      if (!this->ReadOnlyDepthState)
      {
        MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
        desc.depthCompareFunction = MTLCompareFunctionLessEqual;
        desc.depthWriteEnabled = NO;
        this->ReadOnlyDepthState = [device newDepthStencilStateWithDescriptor:desc];
        [desc release];
      }
    }
  }

  bool EnsurePipeline(id<MTLDevice> device, id<MTLLibrary> library, int sampleCount,
    bool writeColor, bool fast, int slabMode)
  {
    id<MTLRenderPipelineState>* slot = nullptr;
    int* cachedSampleCount = nullptr;
    const int fastMode = std::clamp(slabMode, 0, 3);
    if (fast)
    {
      slot = writeColor ? &this->FastPipeline[fastMode] : &this->FastDepthOnlyPipeline[fastMode];
      cachedSampleCount = writeColor ? &this->FastPipelineSampleCount[fastMode]
                                     : &this->FastDepthOnlyPipelineSampleCount[fastMode];
    }
    else
    {
      slot = writeColor ? &this->Pipeline : &this->DepthOnlyPipeline;
      cachedSampleCount =
        writeColor ? &this->PipelineSampleCount : &this->DepthOnlyPipelineSampleCount;
    }
    if (*slot && *cachedSampleCount == sampleCount)
    {
      return true;
    }
    id<MTLFunction> vfn = [library newFunctionWithName:@"vertex_mpr_reslice_main"];
    id<MTLFunction> ffn = nullptr;
    if (fast)
    {
      MTLFunctionConstantValues* consts = [[MTLFunctionConstantValues alloc] init];
      int mode = std::clamp(slabMode, 0, 3);
      [consts setConstantValue:&mode type:MTLDataTypeInt atIndex:52];
      NSError* ferr = nil;
      ffn = [library newFunctionWithName:@"fragment_mpr_reslice_fast_main"
                          constantValues:consts
                                   error:&ferr];
      [consts release];
      if (!ffn)
      {
        std::fprintf(stderr, "vtkMetalImageResliceMapper: fast fragment function: %s\n",
          ferr ? [[ferr localizedDescription] UTF8String] : "unknown error");
      }
    }
    else
    {
      ffn = [library newFunctionWithName:@"fragment_mpr_reslice_main"];
    }
    if (!vfn || !ffn)
    {
      [vfn release];
      [ffn release];
      return false;
    }
    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = vfn;
    pd.fragmentFunction = ffn;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    pd.colorAttachments[0].writeMask =
      writeColor ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pd.rasterSampleCount = static_cast<NSUInteger>(std::max(1, sampleCount));
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    NSError* err = nil;
    id<MTLRenderPipelineState> pipeline =
      [device newRenderPipelineStateWithDescriptor:pd error:&err];
    [pd release];
    [vfn release];
    [ffn release];
    if (!pipeline)
    {
      std::fprintf(stderr, "vtkMetalImageResliceMapper: MPR reslice pipeline: %s\n",
        [[err localizedDescription] UTF8String]);
      return false;
    }
    vtkMetalMRC::ReleaseAndNil(*slot);
    *slot = pipeline;
    *cachedSampleCount = sampleCount;
    return true;
  }

  bool EnsureResamplePipeline(id<MTLDevice> device, id<MTLLibrary> library)
  {
    if (this->ResamplePipeline)
    {
      return true;
    }
    id<MTLFunction> vfn = [library newFunctionWithName:@"vertex_mpr_reslice_main"];
    id<MTLFunction> ffn = [library newFunctionWithName:@"fragment_mpr_reslice_main"];
    if (!vfn || !ffn)
    {
      [vfn release];
      [ffn release];
      return false;
    }
    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = vfn;
    pd.fragmentFunction = ffn;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pd.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pd.rasterSampleCount = 1;
    pd.colorAttachments[0].blendingEnabled = NO;
    NSError* err = nil;
    id<MTLRenderPipelineState> pipeline =
      [device newRenderPipelineStateWithDescriptor:pd error:&err];
    [pd release];
    [vfn release];
    [ffn release];
    if (!pipeline)
    {
      std::fprintf(stderr, "vtkMetalImageResliceMapper: MPR resample pipeline: %s\n",
        [[err localizedDescription] UTF8String]);
      return false;
    }
    vtkMetalMRC::ReleaseAndNil(this->ResamplePipeline);
    this->ResamplePipeline = pipeline;
    return true;
  }

  bool EnsureQuadPipeline(
    id<MTLDevice> device, id<MTLLibrary> library, int sampleCount, bool writeColor)
  {
    id<MTLRenderPipelineState>& slot =
      writeColor ? this->QuadPipeline : this->QuadDepthOnlyPipeline;
    int& cachedSampleCount =
      writeColor ? this->QuadPipelineSampleCount : this->QuadDepthOnlyPipelineSampleCount;
    if (slot && cachedSampleCount == sampleCount)
    {
      return true;
    }
    id<MTLFunction> vfn = [library newFunctionWithName:@"vertex_mpr_reslice_quad_main"];
    id<MTLFunction> ffn = [library newFunctionWithName:@"fragment_mpr_reslice_quad_main"];
    if (!vfn || !ffn)
    {
      [vfn release];
      [ffn release];
      return false;
    }
    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = vfn;
    pd.fragmentFunction = ffn;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    pd.colorAttachments[0].writeMask =
      writeColor ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pd.rasterSampleCount = static_cast<NSUInteger>(std::max(1, sampleCount));
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    NSError* err = nil;
    id<MTLRenderPipelineState> pipeline =
      [device newRenderPipelineStateWithDescriptor:pd error:&err];
    [pd release];
    [vfn release];
    [ffn release];
    if (!pipeline)
    {
      std::fprintf(stderr, "vtkMetalImageResliceMapper: MPR quad pipeline: %s\n",
        [[err localizedDescription] UTF8String]);
      return false;
    }
    vtkMetalMRC::ReleaseAndNil(slot);
    slot = pipeline;
    cachedSampleCount = sampleCount;
    return true;
  }

  bool EnsureResampleTargets(id<MTLDevice> device, int width, int height)
  {
    if (width <= 0 || height <= 0)
    {
      return false;
    }
    if (this->ResampleTexture && this->ResampleDepthTexture &&
      this->ResampleTextureWidth == width && this->ResampleTextureHeight == height)
    {
      return true;
    }
    MTLTextureDescriptor* cd = [[MTLTextureDescriptor alloc] init];
    cd.textureType = MTLTextureType2D;
    cd.pixelFormat = MTLPixelFormatRGBA8Unorm;
    cd.width = static_cast<NSUInteger>(width);
    cd.height = static_cast<NSUInteger>(height);
    cd.mipmapLevelCount = 1;
    cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    cd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> color = [device newTextureWithDescriptor:cd];
    [cd release];
    MTLTextureDescriptor* dd = [[MTLTextureDescriptor alloc] init];
    dd.textureType = MTLTextureType2D;
    dd.pixelFormat = MTLPixelFormatDepth32Float;
    dd.width = static_cast<NSUInteger>(width);
    dd.height = static_cast<NSUInteger>(height);
    dd.mipmapLevelCount = 1;
    dd.usage = MTLTextureUsageRenderTarget;
    dd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> depth = [device newTextureWithDescriptor:dd];
    [dd release];
    if (!color || !depth)
    {
      [color release];
      [depth release];
      return false;
    }
    vtkMetalMRC::ReleaseAndNil(this->ResampleTexture);
    vtkMetalMRC::ReleaseAndNil(this->ResampleDepthTexture);
    this->ResampleTexture = color;
    this->ResampleDepthTexture = depth;
    this->ResampleTextureWidth = width;
    this->ResampleTextureHeight = height;
    return true;
  }

  void Release()
  {
    vtkMetalMRC::ReleaseAndNil(this->VolumeTexture);
    vtkMetalMRC::ReleaseAndNil(this->LutTexture);
    vtkMetalMRC::ReleaseAndNil(this->WarpTexture);
    vtkMetalMRC::ReleaseAndNil(this->LinearSampler);
    vtkMetalMRC::ReleaseAndNil(this->NearestSampler);
    vtkMetalMRC::ReleaseAndNil(this->LinearRepeatSampler);
    vtkMetalMRC::ReleaseAndNil(this->NearestRepeatSampler);
    vtkMetalMRC::ReleaseAndNil(this->Pipeline);
    vtkMetalMRC::ReleaseAndNil(this->DepthOnlyPipeline);
    for (int i = 0; i < 4; ++i)
    {
      vtkMetalMRC::ReleaseAndNil(this->FastPipeline[i]);
      vtkMetalMRC::ReleaseAndNil(this->FastDepthOnlyPipeline[i]);
    }
    vtkMetalMRC::ReleaseAndNil(this->QuadPipeline);
    vtkMetalMRC::ReleaseAndNil(this->QuadDepthOnlyPipeline);
    vtkMetalMRC::ReleaseAndNil(this->ResamplePipeline);
    vtkMetalMRC::ReleaseAndNil(this->ResampleTexture);
    vtkMetalMRC::ReleaseAndNil(this->ResampleDepthTexture);
    vtkMetalMRC::ReleaseAndNil(this->OpaqueDepthState);
    vtkMetalMRC::ReleaseAndNil(this->ReadOnlyDepthState);
    vtkMetalMRC::ReleaseAndNil(this->UniformBuffer);
    vtkMetalMRC::ReleaseAndNil(this->ResampleUniformBuffer);
    vtkMetalMRC::ReleaseAndNil(this->Pass2VertexBuffer);
    this->PipelineSampleCount = 0;
    this->DepthOnlyPipelineSampleCount = 0;
    this->QuadPipelineSampleCount = 0;
    this->QuadDepthOnlyPipelineSampleCount = 0;
    this->ResampleTextureWidth = 0;
    this->ResampleTextureHeight = 0;
    this->CachedScalarArray = nullptr;
    this->CachedScalarMTime = 0;
    this->CachedDims[0] = this->CachedDims[1] = this->CachedDims[2] = 0;
    this->CachedScalarType = -1;
    this->CachedScalarComponents = 0;
    this->CachedScalarPointer = nullptr;
    this->VolumeTextureFormat = MTLPixelFormatInvalid;
    std::vector<unsigned char>().swap(this->StagingU8);
    std::vector<unsigned short>().swap(this->StagingU16);
    std::vector<float>().swap(this->StagingFloat);
    for (int i = 0; i < 3; ++i)
    {
      if (this->StagingRing[i].Command)
      {
        [this->StagingRing[i].Command release];
        this->StagingRing[i].Command = nil;
      }
      vtkMetalMRC::ReleaseAndNil(this->StagingRing[i].Buffer);
      this->StagingRing[i].Capacity = 0;
    }
    this->NextStagingSlot = 0;
    this->CachedLut = nullptr;
    this->CachedLutMTime = 0;
    this->CachedLutColors = 0;
    this->CachedLutMode = 0;
    this->CachedLutDenseWidth = 0;
    this->CachedLutIndexedMin = 0;
    this->WarpTextureIsPlaceholder = true;
    this->CachedWarpTransform = nullptr;
    this->CachedWarpTransformMTime = 0;
    this->CachedWarpInputMTime = 0;
    std::memset(this->CachedWarpAxes, 0, sizeof(this->CachedWarpAxes));
    std::memset(this->CachedWarpInMatrix, 0, sizeof(this->CachedWarpInMatrix));
    std::memset(this->CachedWarpResolution, 0, sizeof(this->CachedWarpResolution));
  }
};

//------------------------------------------------------------------------------
vtkStandardNewMacro(vtkMetalImageResliceMapper);

//------------------------------------------------------------------------------
vtkMetalImageResliceMapper::vtkMetalImageResliceMapper()
  : Internals(new vtkMetalImageResliceMapper::vtkInternals())
{
}

//------------------------------------------------------------------------------
vtkMetalImageResliceMapper::~vtkMetalImageResliceMapper()
{
  this->Internals->Release();
  delete this->Internals;
  this->Internals = nullptr;
}

//------------------------------------------------------------------------------
vtkOverrideAttribute* vtkMetalImageResliceMapper::CreateOverrideAttributes()
{
  return vtkOverrideAttribute::CreateAttributeChain("RenderingBackend", "Metal", nullptr);
}

//------------------------------------------------------------------------------
void vtkMetalImageResliceMapper::ReleaseGraphicsResources(vtkWindow* win)
{
  this->Internals->Release();
  this->Superclass::ReleaseGraphicsResources(win);
}

//------------------------------------------------------------------------------
double* vtkMetalImageResliceMapper::GetBounds()
{
  vtkImageData* input = this->GetInput();
  if (!input)
  {
    vtkMath::UninitializeBounds(this->Bounds);
    return this->Bounds;
  }

  int extent[6];
  input->GetExtent(extent);
  double spacing[3];
  double origin[3];
  input->GetSpacing(spacing);
  input->GetOrigin(origin);
  const double* direction = input->GetDirectionMatrix()->GetData();
  const double border = 0.5 * (this->Border != 0);
  const double lo[3] = { extent[0] - border, extent[2] - border, extent[4] - border };
  const double hi[3] = { extent[1] + border, extent[3] + border, extent[5] + border };

  bool first = true;
  for (int k = 0; k < 2; ++k)
  {
    const double kval = k ? hi[2] : lo[2];
    for (int j = 0; j < 2; ++j)
    {
      const double jval = j ? hi[1] : lo[1];
      for (int i = 0; i < 2; ++i)
      {
        const double ival = i ? hi[0] : lo[0];
        double point[3];
        for (int c = 0; c < 3; ++c)
        {
          point[c] = ival * spacing[0] * direction[c * 3] +
            jval * spacing[1] * direction[c * 3 + 1] +
            kval * spacing[2] * direction[c * 3 + 2] + origin[c];
        }
        if (first)
        {
          this->Bounds[0] = this->Bounds[1] = point[0];
          this->Bounds[2] = this->Bounds[3] = point[1];
          this->Bounds[4] = this->Bounds[5] = point[2];
          first = false;
        }
        else
        {
          for (int c = 0; c < 3; ++c)
          {
            if (point[c] < this->Bounds[c * 2])
            {
              this->Bounds[c * 2] = point[c];
            }
            if (point[c] > this->Bounds[c * 2 + 1])
            {
              this->Bounds[c * 2 + 1] = point[c];
            }
          }
        }
      }
    }
  }
  return this->Bounds;
}

//------------------------------------------------------------------------------
void vtkMetalImageResliceMapper::SyncInputInformation()
{
  vtkImageData* input = this->GetInput();
  if (!input)
  {
    return;
  }
  input->GetExtent(this->DataWholeExtent);
  input->GetSpacing(this->DataSpacing);
  input->GetOrigin(this->DataOrigin);
  const double* direction = input->GetDirectionMatrix()->GetData();
  std::memcpy(this->DataDirection, direction, 9 * sizeof(double));
}

//------------------------------------------------------------------------------
bool vtkMetalImageResliceMapper::Update(int port)
{
  (void)port;
  this->RenderInfoFresh = false;
  this->PrepareResampleMode();
  this->SyncInputInformation();

  vtkRenderer* ren = this->GetCurrentRenderer();
  vtkImageSlice* prop = this->GetCurrentProp();
  if (ren && prop)
  {
    this->UpdateRenderInformation(ren, prop);
    this->RenderInfoFresh = true;
  }
  this->UpdateTime.Modified();
  return true;
}

//------------------------------------------------------------------------------
void vtkMetalImageResliceMapper::Render(vtkRenderer* ren, vtkImageSlice* prop)
{
  // Spike escape hatch: force the CPU implementation for reference captures.
  const char* disable = std::getenv("VTK_METAL_RESLICE_DISABLE");
  if (disable && disable[0] != '\0' && disable[0] != '0')
  {
    this->GPUUsedLastRender = false;
    this->ResliceNeedUpdate = 1;
    this->vtkImageResliceMapper::Update(-1);
    this->Superclass::Render(ren, prop);
    return;
  }

  if (this->RenderGPU(ren, prop))
  {
    this->GPUUsedLastRender = true;
    this->ResliceNeedUpdate = 0;
    this->TimeToDraw = 0.0001;
    this->RenderInfoFresh = false;
    return;
  }

  this->GPUUsedLastRender = false;
  this->ResliceNeedUpdate = 1;
  this->RenderInfoFresh = false;
  this->vtkImageResliceMapper::Update(-1);
  this->Superclass::Render(ren, prop);
}

//------------------------------------------------------------------------------
bool vtkMetalImageResliceMapper::IsGPUCompatible(vtkRenderer* ren, vtkImageSlice* prop)
{
  if (!ren || !prop)
  {
    return false;
  }
  vtkImageData* input = this->GetInput();
  vtkImageProperty* property = prop->GetProperty();
  if (!input || !property || !this->ImageReslice)
  {
    return false;
  }
  if (this->GetInputConnection(0, 0) == nullptr)
  {
    return false;
  }
  const int components = input->GetNumberOfScalarComponents();
  if (components < 1 || components > 4)
  {
    return false;
  }
  const int scalarType = input->GetScalarType();
  if (!IsSupportedScalarType(scalarType))
  {
    return false;
  }
  vtkScalarsToColors* effectiveLut = property->GetLookupTable();
  if (!effectiveLut)
  {
    effectiveLut = this->DefaultLookupTable;
  }
  const bool lutUpdatedByPipeline = (this->ImageReslice->GetLookupTable() == effectiveLut);
  if (components > 1)
  {
    if (this->SeparateWindowLevelOperation ||
      !IsMultiComponentVectorMode(effectiveLut, components))
    {
      return false;
    }
  }
  vtkNew<vtkMatrix4x4> resliceTransformMatrix;
  if (!BuildResliceTransformMatrix(this->ImageReslice, resliceTransformMatrix))
  {
    vtkNew<vtkMatrix4x4> axesMatrix;
    if (!BuildAffineAxesMatrix(this->ImageReslice, axesMatrix))
    {
      return false;
    }
  }
  if (this->Streaming)
  {
    return false;
  }
  if (this->ImageReslice->GetStencil() || this->ImageReslice->GetGenerateStencilOutput())
  {
    return false;
  }
  if (this->ImageReslice->GetInterpolationMode() == VTK_RESLICE_CUBIC)
  {
    return false;
  }
  vtkImageInterpolator* imageInterpolator =
    vtkImageInterpolator::SafeDownCast(this->ImageReslice->GetInterpolator());
  if (!imageInterpolator ||
    (imageInterpolator->GetInterpolationMode() != VTK_NEAREST_INTERPOLATION &&
      imageInterpolator->GetInterpolationMode() != VTK_LINEAR_INTERPOLATION))
  {
    return false;
  }
  if (property->GetCheckerboard() || property->GetBacking() || this->Background)
  {
    return false;
  }
  if (property->GetInterpolationType() != VTK_NEAREST_INTERPOLATION &&
    property->GetInterpolationType() != VTK_LINEAR_INTERPOLATION)
  {
    return false;
  }
  if (this->ImageReslice->GetOutputFormat() != VTK_RGBA)
  {
    return false;
  }
  if (ren->GetSelector())
  {
    return false;
  }
  int dims[3];
  input->GetDimensions(dims);
  if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 ||
    dims[0] > 2048 || dims[1] > 2048 || dims[2] > 2048)
  {
    return false;
  }
  if (vtkPlaneCollection* clipPlanes = this->GetClippingPlanes())
  {
    if (clipPlanes->GetNumberOfItems() > 6)
    {
      return false;
    }
  }
  vtkScalarsToColors* lut = effectiveLut;
  if (!lut)
  {
    return false;
  }
  vtkLookupTable* table = vtkLookupTable::SafeDownCast(lut);
  if (lut->GetIndexedLookup() && !table)
  {
    return false;
  }
  const bool indexedLookup = table && table->GetIndexedLookup();
  if (lutUpdatedByPipeline && !indexedLookup)
  {
    const double* rangePtr = lut->GetRange();
    if (!(rangePtr[1] > rangePtr[0]))
    {
      return false;
    }
  }
  else if (!lutUpdatedByPipeline && property->GetLookupTable() == nullptr)
  {
    if (!(property->GetColorWindow() > 0.0))
    {
      return false;
    }
  }
  if (table)
  {
    if (table->GetNumberOfColors() <= 0)
    {
      return false;
    }
    if (indexedLookup)
    {
      int minValue = 0, denseWidth = 0;
      if (!ValidateIndexedLookupTable(table, minValue, denseWidth))
      {
        return false;
      }
    }
    else if (table->GetScale() != VTK_SCALE_LINEAR && table->GetScale() != VTK_SCALE_LOG10)
    {
      return false;
    }
  }
  return true;
}

//------------------------------------------------------------------------------
bool vtkMetalImageResliceMapper::RenderGPU(vtkRenderer* ren, vtkImageSlice* prop)
{
  vtkMetalRenderWindow* renWin = ren ? vtkMetalRenderWindow::SafeDownCast(ren->GetRenderWindow())
                                     : nullptr;
  if (!renWin)
  {
    return false;
  }
  id<MTLDevice> device = (id<MTLDevice>)renWin->GetMetalDevice();
  id<MTLRenderCommandEncoder> encoder =
    (id<MTLRenderCommandEncoder>)renWin->GetCurrentRenderCommandEncoder();
  if (!device || !encoder)
  {
    return false;
  }
  if (!this->RenderInfoFresh)
  {
    if (vtkAlgorithmOutput* conn = this->GetInputConnection(0, 0))
    {
      if (vtkAlgorithm* producer = conn->GetProducer())
      {
        producer->Update();
      }
    }
    this->SyncInputInformation();
    this->UpdateRenderInformation(ren, prop);
    this->RenderInfoFresh = true;
  }
  if (!this->IsGPUCompatible(ren, prop))
  {
    return false;
  }
  const bool screenResampled = this->InternalResampleToScreenPixels != 0;
  // CPU uses a screen-aligned fullscreen quad only when resampling to screen
  // pixels with a camera-facing slice and separate window/level off. In every
  // other configuration it maps the reslice texture onto the slice polygon, so
  // mirror that geometry (the fullscreen shortcut assumes screen index ==
  // output index, which only holds for the camera-facing grid).
  const bool fullscreenPath =
    screenResampled && this->SliceFacesCamera && !this->SeparateWindowLevelOperation;
  const bool separateOff = this->SeparateWindowLevelOperation != 0;

  // Match vtkImageSliceMapper's stack passes without backing/background:
  // pass 0 (Color/Depth off) draws nothing; pass 1 writes color only; pass 2
  // writes depth only; the normal single-image pass writes both. Backing and
  // background are rejected by IsGPUCompatible and stay on the CPU path.
  const bool drawTexture = this->ColorEnable || this->DepthEnable;
  if (!drawTexture)
  {
    return true;
  }
  const bool writeColor = this->ColorEnable || this->MatteEnable;
  const bool writeDepth = this->DepthEnable;
  id<MTLCommandQueue> queue = (id<MTLCommandQueue>)renWin->GetMetalQueue();
  if (!queue)
  {
    return false;
  }

  vtkImageData* input = this->GetInput();
  vtkImageProperty* property = prop->GetProperty();
  double spacing[3];
  double origin[3];
  double direction[9];
  input->GetSpacing(spacing);
  input->GetOrigin(origin);
  const double* dirPtr = input->GetDirectionMatrix()->GetData();
  for (int i = 0; i < 9; ++i)
  {
    direction[i] = dirPtr[i];
  }
  int dims[3];
  input->GetDimensions(dims);
  int inputExtent[6];
  input->GetExtent(inputExtent);
  int scalarType = input->GetScalarType();
  int components = input->GetNumberOfScalarComponents();

  // Materialize upstream pipeline input without running ImageReslice itself.
  if (vtkAlgorithm* producer = this->GetInputConnection(0, 0)->GetProducer())
  {
    producer->Update();
  }

  vtkScalarsToColors* lut = this->ImageReslice->GetLookupTable();
  const double* rangePtr = lut->GetRange();
  double range[2] = { rangePtr[0], rangePtr[1] };

  // Build output-index -> input-index matrix exactly like vtkImageReslice::GetIndexMatrix.
  double outOrigin[3], outSpacing[3], outDirection[9], inInvDirection[9];
  this->ImageReslice->GetOutputOrigin(outOrigin);
  this->ImageReslice->GetOutputSpacing(outSpacing);
  const double* outDirPtr = this->ImageReslice->GetOutputDirection();
  for (int i = 0; i < 9; ++i)
  {
    outDirection[i] = outDirPtr[i];
  }
  const double* inDirPtr = direction;
  if (!IsIdentity3x3(inDirPtr))
  {
    vtkMatrix3x3::Invert(direction, inInvDirection);
  }
  else
  {
    vtkMatrix3x3::Identity(inInvDirection);
  }
  vtkNew<vtkMatrix4x4> inMatrix;
  vtkNew<vtkMatrix4x4> outMatrix;
  for (int i = 0; i < 3; ++i)
  {
    for (int j = 0; j < 3; ++j)
    {
      inMatrix->Element[i][j] = inInvDirection[3 * i + j] / spacing[i];
      inMatrix->Element[i][3] -= inInvDirection[3 * i + j] * origin[j] / spacing[i];
    }
    for (int j = 0; j < 3; ++j)
    {
      outMatrix->Element[i][j] = outDirection[3 * i + j] * outSpacing[j];
    }
    outMatrix->Element[i][3] = outOrigin[i];
  }
  vtkAbstractTransform* resliceTransform = this->ImageReslice->GetResliceTransform();
  const bool nonlinearTransform =
    resliceTransform && !vtkHomogeneousTransform::SafeDownCast(resliceTransform);
  bool warpEnabled = false;
  vtkNew<vtkMatrix4x4> indexMatrix;
  if (nonlinearTransform)
  {
    vtkNew<vtkMatrix4x4> axesMatrix;
    if (!BuildAffineAxesMatrix(this->ImageReslice, axesMatrix))
    {
      return false;
    }
    MultiplyVTK(axesMatrix, outMatrix, indexMatrix);
    if (!this->Internals->EnsureWarpTexture(
          device, queue, resliceTransform, input, axesMatrix, inMatrix))
    {
      return false;
    }
    warpEnabled = true;
  }
  else
  {
    if (this->Internals->WarpTexture && !this->Internals->WarpTextureIsPlaceholder)
    {
      vtkMetalMRC::ReleaseAndNil(this->Internals->WarpTexture);
      this->Internals->WarpTextureIsPlaceholder = true;
      this->Internals->CachedWarpTransform = nullptr;
      this->Internals->CachedWarpTransformMTime = 0;
      this->Internals->CachedWarpInputMTime = 0;
    }
    vtkNew<vtkMatrix4x4> resliceTransformMatrix;
    if (!BuildResliceTransformMatrix(this->ImageReslice, resliceTransformMatrix))
    {
      return false;
    }
    vtkNew<vtkMatrix4x4> transformedOutMatrix;
    MultiplyVTK(resliceTransformMatrix, outMatrix, transformedOutMatrix);
    MultiplyVTK(inMatrix, transformedOutMatrix, indexMatrix);
  }

  vtkNew<vtkMatrix4x4> propMatrix;
  prop->GetMatrix(propMatrix);
  vtkNew<vtkMatrix4x4> outputIndexToWorld;
  MultiplyVTK(propMatrix, outMatrix, outputIndexToWorld);

  float vp[16];
  vtkMetalCamera* metalCamera = vtkMetalCamera::SafeDownCast(ren->GetActiveCamera());
  if (metalCamera)
  {
    const float* sceneData = static_cast<const float*>(metalCamera->GetCachedSceneTransforms());
    const float* V = sceneData;
    const float* P = sceneData + 16;
    for (int c = 0; c < 4; ++c)
    {
      for (int r = 0; r < 4; ++r)
      {
        vp[c * 4 + r] = P[0 * 4 + r] * V[c * 4 + 0] + P[1 * 4 + r] * V[c * 4 + 1] +
          P[2 * 4 + r] * V[c * 4 + 2] + P[3 * 4 + r] * V[c * 4 + 3];
      }
    }
  }
  else
  {
    int tileOrigin[2], tileSize[2];
    ren->GetTiledSizeAndOrigin(&tileSize[0], &tileSize[1], &tileOrigin[0], &tileOrigin[1]);
    vtkCamera* cam = ren->GetActiveCamera();
    double aspect = (tileSize[1] > 0) ? static_cast<double>(tileSize[0]) / tileSize[1] : 1.0;
    vtkMatrix4x4* V4 = cam->GetViewTransformMatrix();
    vtkMatrix4x4* P4 = cam->GetProjectionTransformMatrix(aspect, 0.0, 1.0);
    for (int c = 0; c < 4; ++c)
    {
      for (int r = 0; r < 4; ++r)
      {
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k)
        {
          sum += static_cast<float>(P4->GetElement(r, k)) *
            static_cast<float>(V4->GetElement(k, c));
        }
        vp[c * 4 + r] = sum;
      }
    }
  }
  simd_float4x4 vpSimd;
  memcpy(&vpSimd, vp, sizeof(vp));
  simd_float4x4 outputIndexToWorldSimd;
  CopyVTKToSimdColumnMajor(outputIndexToWorld, outputIndexToWorldSimd);
  simd_float4x4 outputIndexToClipSimd = MultiplySimd(vpSimd, outputIndexToWorldSimd);
  simd_float4x4 outputToInputSimd;
  CopyVTKToSimdColumnMajor(indexMatrix, outputToInputSimd);

  // Get/create and upload the 3D volume texture.
  vtkDataArray* scalars = input->GetPointData()->GetScalars();
  if (!scalars)
  {
    return false;
  }
  void* scalarPtr = scalars->GetVoidPointer(0);
  vtkMTimeType scalarM = scalars->GetMTime();
  bool needVolumeUpload = (this->Internals->CachedScalarArray != scalars ||
    this->Internals->CachedScalarMTime != scalarM ||
    this->Internals->CachedDims[0] != dims[0] ||
    this->Internals->CachedDims[1] != dims[1] ||
    this->Internals->CachedDims[2] != dims[2] ||
    this->Internals->CachedScalarType != scalarType ||
    this->Internals->CachedScalarComponents != components ||
    this->Internals->CachedScalarPointer != scalarPtr ||
    this->Internals->VolumeTexture == nil);
  if (needVolumeUpload)
  {
    const size_t voxelCount =
      static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[2]);
    // Keep the conversion buffers across slices: 2D scrolling uploads a new
    // scalar array every frame with identical dimensions, so reusing the
    // vectors avoids a fresh allocation and zero-fill per frame.
    std::vector<unsigned char>& stagingU8 = this->Internals->StagingU8;
    std::vector<unsigned short>& stagingU16 = this->Internals->StagingU16;
    std::vector<float>& stagingFloat = this->Internals->StagingFloat;
    MTLPixelFormat format = MTLPixelFormatR32Float;
    size_t bytesPerPixel = sizeof(float);
    float bias = 0.0f;
    float scale = 1.0f;
    const void* uploadPtr = scalarPtr;

    if (components == 1)
    {
      switch (scalarType)
      {
        case VTK_UNSIGNED_CHAR:
          format = MTLPixelFormatR8Unorm;
          bytesPerPixel = 1;
          scale = 255.0f;
          break;
        case VTK_CHAR:
        case VTK_SIGNED_CHAR:
        {
          stagingU8.resize(voxelCount);
          if (scalarType == VTK_CHAR)
          {
            const char* src = static_cast<const char*>(scalarPtr);
            for (size_t i = 0; i < voxelCount; ++i)
            {
              stagingU8[i] = static_cast<unsigned char>(
                static_cast<int>(static_cast<signed char>(src[i])) + 128);
            }
          }
          else
          {
            const signed char* src = static_cast<const signed char*>(scalarPtr);
            for (size_t i = 0; i < voxelCount; ++i)
            {
              stagingU8[i] = static_cast<unsigned char>(static_cast<int>(src[i]) + 128);
            }
          }
          format = MTLPixelFormatR8Unorm;
          bytesPerPixel = 1;
          scale = 255.0f;
          bias = -128.0f;
          uploadPtr = stagingU8.data();
          break;
        }
        case VTK_UNSIGNED_SHORT:
          format = MTLPixelFormatR16Unorm;
          bytesPerPixel = 2;
          scale = 65535.0f;
          break;
        case VTK_SHORT:
        {
          stagingU16.resize(voxelCount);
          const short* src = static_cast<const short*>(scalarPtr);
          for (size_t i = 0; i < voxelCount; ++i)
          {
            stagingU16[i] = static_cast<unsigned short>(static_cast<int>(src[i]) + 32768);
          }
          format = MTLPixelFormatR16Unorm;
          bytesPerPixel = 2;
          scale = 65535.0f;
          bias = -32768.0f;
          uploadPtr = stagingU16.data();
          break;
        }
        case VTK_FLOAT:
        {
          const float* src = static_cast<const float*>(scalarPtr);
          double minVal = VTK_DOUBLE_MAX;
          double maxVal = -VTK_DOUBLE_MAX;
          bool finite = true;
          for (size_t i = 0; i < voxelCount; ++i)
          {
            const double v = static_cast<double>(src[i]);
            if (!std::isfinite(v))
            {
              finite = false;
              break;
            }
            minVal = std::min(minVal, v);
            maxVal = std::max(maxVal, v);
          }
          const double dataSpan = maxVal - minVal;
          const double lutSpan = std::fabs(range[1] - range[0]);
          const char* disableCompact = std::getenv("VTK_METAL_RESLICE_NO_COMPACT_FLOAT");
          const bool allowCompact =
            !(disableCompact && disableCompact[0] != '\0' && disableCompact[0] != '0');
          // Quantize float volumes to 16-bit normalized when the step is
          // sub-LUT-bin (<= 1/1024 of the LUT window), halving the 3D texture
          // memory (the dominant GPU memory cost for CT/MR study volumes).
          // Keep full float32 when outliers/invalid values would make that lossy.
          if (allowCompact && finite && dataSpan > 0.0 && std::isfinite(dataSpan) &&
            dataSpan <= 1e30 && std::isfinite(lutSpan) && lutSpan > 0.0 &&
            dataSpan <= 1024.0 * lutSpan)
          {
            stagingU16.resize(voxelCount);
            const double inv = 65535.0 / dataSpan;
            for (size_t i = 0; i < voxelCount; ++i)
            {
              long q = std::lround((static_cast<double>(src[i]) - minVal) * inv);
              q = std::max<long>(0, std::min<long>(65535, q));
              stagingU16[i] = static_cast<unsigned short>(q);
            }
            format = MTLPixelFormatR16Unorm;
            bytesPerPixel = 2;
            scale = static_cast<float>(dataSpan);
            bias = static_cast<float>(minVal);
            uploadPtr = stagingU16.data();
          }
          else
          {
            format = MTLPixelFormatR32Float;
            bytesPerPixel = 4;
            uploadPtr = scalarPtr;
          }
          break;
        }
        case VTK_UNSIGNED_INT:
        case VTK_INT:
        case VTK_DOUBLE:
        {
          stagingFloat.resize(voxelCount);
          if (scalarType == VTK_UNSIGNED_INT)
          {
            const unsigned int* src = static_cast<const unsigned int*>(scalarPtr);
            for (size_t i = 0; i < voxelCount; ++i)
            {
              stagingFloat[i] = static_cast<float>(src[i]);
            }
          }
          else if (scalarType == VTK_INT)
          {
            const int* src = static_cast<const int*>(scalarPtr);
            for (size_t i = 0; i < voxelCount; ++i)
            {
              stagingFloat[i] = static_cast<float>(src[i]);
            }
          }
          else
          {
            const double* src = static_cast<const double*>(scalarPtr);
            for (size_t i = 0; i < voxelCount; ++i)
            {
              stagingFloat[i] = static_cast<float>(src[i]);
            }
          }
          format = MTLPixelFormatR32Float;
          bytesPerPixel = 4;
          uploadPtr = stagingFloat.data();
          break;
        }
        default:
          return false;
      }
    }
    else
    {
      if (scalarType == VTK_UNSIGNED_CHAR)
      {
        format = MTLPixelFormatRGBA8Unorm;
        bytesPerPixel = 4;
        scale = 255.0f;
        if (components == 4)
        {
          uploadPtr = scalarPtr;
        }
        else
        {
          stagingU8.resize(voxelCount * 4);
          ExpandToRGBA8(static_cast<const unsigned char*>(scalarPtr), stagingU8.data(),
            voxelCount, components, 255);
          uploadPtr = stagingU8.data();
        }
      }
      else if (scalarType == VTK_UNSIGNED_SHORT)
      {
        format = MTLPixelFormatRGBA16Unorm;
        bytesPerPixel = 8;
        scale = 65535.0f;
        if (components == 4)
        {
          uploadPtr = scalarPtr;
        }
        else
        {
          stagingU16.resize(voxelCount * 4);
          ExpandToRGBA16(static_cast<const unsigned short*>(scalarPtr), stagingU16.data(),
            voxelCount, components, 65535);
          uploadPtr = stagingU16.data();
        }
      }
      else
      {
        // Vector data in any other scalar type is expanded to RGBA float.
        format = MTLPixelFormatRGBA32Float;
        bytesPerPixel = 16;
        scale = 1.0f;
        if (scalarType == VTK_FLOAT && components == 4)
        {
          uploadPtr = scalarPtr;
        }
        else
        {
          stagingFloat.resize(voxelCount * 4);
          switch (scalarType)
          {
            case VTK_FLOAT:
              ExpandToRGBAFloat(
                static_cast<const float*>(scalarPtr), stagingFloat.data(), voxelCount, components);
              break;
            case VTK_CHAR:
              ExpandToRGBAFloat(
                static_cast<const char*>(scalarPtr), stagingFloat.data(), voxelCount, components);
              break;
            case VTK_SIGNED_CHAR:
              ExpandToRGBAFloat(static_cast<const signed char*>(scalarPtr), stagingFloat.data(),
                voxelCount, components);
              break;
            case VTK_SHORT:
              ExpandToRGBAFloat(
                static_cast<const short*>(scalarPtr), stagingFloat.data(), voxelCount, components);
              break;
            case VTK_UNSIGNED_INT:
              ExpandToRGBAFloat(static_cast<const unsigned int*>(scalarPtr), stagingFloat.data(),
                voxelCount, components);
              break;
            case VTK_INT:
              ExpandToRGBAFloat(
                static_cast<const int*>(scalarPtr), stagingFloat.data(), voxelCount, components);
              break;
            case VTK_DOUBLE:
              ExpandToRGBAFloat(
                static_cast<const double*>(scalarPtr), stagingFloat.data(), voxelCount, components);
              break;
            default:
              return false;
          }
          uploadPtr = stagingFloat.data();
        }
      }
    }

    // Reuse the 3D texture when only the slice contents changed (same dims
    // and pixel format). 2D scrolling otherwise creates and destroys an AGX
    // texture every displayed slice.
    const bool reuseTexture = this->Internals->VolumeTexture != nil &&
      this->Internals->VolumeTextureFormat == format &&
      this->Internals->CachedDims[0] == dims[0] &&
      this->Internals->CachedDims[1] == dims[1] &&
      this->Internals->CachedDims[2] == dims[2];
    id<MTLTexture> tex = nil;
    bool ownsTexture = false;
    if (reuseTexture)
    {
      tex = this->Internals->VolumeTexture;
    }
    else
    {
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = MTLTextureType3D;
      desc.pixelFormat = format;
      desc.width = static_cast<NSUInteger>(dims[0]);
      desc.height = static_cast<NSUInteger>(dims[1]);
      desc.depth = static_cast<NSUInteger>(dims[2]);
      desc.mipmapLevelCount = 1;
      desc.usage = MTLTextureUsageShaderRead;
      desc.storageMode = MTLStorageModePrivate;
      desc.allowGPUOptimizedContents = YES;
      tex = [device newTextureWithDescriptor:desc];
      [desc release];
      if (!tex)
      {
        return false;
      }
      ownsTexture = true;
    }
    const NSUInteger rowBytes = static_cast<NSUInteger>(dims[0]) * bytesPerPixel;
    const NSUInteger imageBytes = rowBytes * static_cast<NSUInteger>(dims[1]);
    const NSUInteger totalBytes = imageBytes * static_cast<NSUInteger>(dims[2]);
    // 2D scrolling uploads one small slice per frame. Reuse a tri-buffered
    // shared staging allocation instead of allocating an IOGPU buffer per
    // slice; wait on the previous command buffer only if that slot is still
    // in flight so we never overwrite bytes the GPU is reading.
    const bool poolStaging =
      dims[2] == 1 && totalBytes <= 4u * 1024u * 1024u;
    int pooledSlotIndex = -1;
    id<MTLBuffer> staging = nil;
    if (poolStaging)
    {
      const int slotIndex = this->Internals->NextStagingSlot;
      this->Internals->NextStagingSlot = (slotIndex + 1) % 3;
      auto& slot = this->Internals->StagingRing[slotIndex];
      if (slot.Command)
      {
        [slot.Command waitUntilCompleted];
        [slot.Command release];
        slot.Command = nil;
      }
      if (slot.Buffer && slot.Capacity < totalBytes)
      {
        vtkMetalMRC::ReleaseAndNil(slot.Buffer);
        slot.Capacity = 0;
      }
      if (!slot.Buffer)
      {
        slot.Buffer = [device newBufferWithLength:totalBytes
                                         options:MTLResourceStorageModeShared];
        if (!slot.Buffer)
        {
          if (ownsTexture) [tex release];
          return false;
        }
        slot.Capacity = totalBytes;
      }
      if (uploadPtr)
      {
        std::memcpy([slot.Buffer contents], uploadPtr, totalBytes);
      }
      staging = slot.Buffer;
      pooledSlotIndex = slotIndex;
    }
    else
    {
      staging =
        [device newBufferWithBytes:uploadPtr length:totalBytes options:MTLResourceStorageModeShared];
      if (!staging)
      {
        if (ownsTexture) [tex release];
        return false;
      }
    }
    id<MTLCommandBuffer> uploadCmd = [queue commandBuffer];
    if (!uploadCmd)
    {
      if (pooledSlotIndex < 0) [staging release];
      if (ownsTexture) [tex release];
      return false;
    }
    id<MTLBlitCommandEncoder> blit = [uploadCmd blitCommandEncoder];
    if (!blit)
    {
      [uploadCmd commit];
      if (pooledSlotIndex < 0) [staging release];
      if (ownsTexture) [tex release];
      return false;
    }
    [blit copyFromBuffer:staging
             sourceOffset:0
      sourceBytesPerRow:rowBytes
    sourceBytesPerImage:imageBytes
             sourceSize:MTLSizeMake(static_cast<NSUInteger>(dims[0]),
               static_cast<NSUInteger>(dims[1]), static_cast<NSUInteger>(dims[2]))
              toTexture:tex
       destinationSlice:0
       destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    [uploadCmd commit];
    if (pooledSlotIndex >= 0)
    {
      this->Internals->StagingRing[pooledSlotIndex].Command = [uploadCmd retain];
    }
    else
    {
      [staging release];
    }
    if (ownsTexture)
    {
      vtkMetalMRC::ReleaseAndNil(this->Internals->VolumeTexture);
      this->Internals->VolumeTexture = tex;
      this->Internals->VolumeTextureFormat = format;
    }
    this->Internals->CachedScalarArray = scalars;
    this->Internals->CachedScalarMTime = scalarM;
    this->Internals->CachedDims[0] = dims[0];
    this->Internals->CachedDims[1] = dims[1];
    this->Internals->CachedDims[2] = dims[2];
    this->Internals->CachedScalarType = scalarType;
    this->Internals->CachedScalarComponents = components;
    this->Internals->CachedScalarPointer = scalarPtr;
    this->Internals->ScalarBias = bias;
    this->Internals->ScalarScale = scale;
  }

  // LUT: default grayscale ramp, non-indexed vtkLookupTable (linear/log10),
  // or integer-bounded indexed vtkLookupTable.
  int lutMode = 0;
  double lutRange[2] = { range[0], range[1] };
  double lutAlpha = std::clamp(lut->GetAlpha(), 0.0, 1.0);
  const bool baseGrayMap = property->GetLookupTable() == nullptr &&
    std::strcmp(lut->GetClassName(), "vtkScalarsToColors") == 0 && lut->GetAlpha() >= 1.0;
  const bool defaultGrayMap =
    (this->SeparateWindowLevelOperation && property->GetLookupTable() == nullptr) ||
    baseGrayMap;
  if (this->SeparateWindowLevelOperation && property->GetLookupTable() == nullptr)
  {
    const double colorWindow = property->GetColorWindow();
    const double colorLevel = property->GetColorLevel();
    lutRange[0] = colorLevel - 0.5 * colorWindow;
    lutRange[1] = colorLevel + 0.5 * colorWindow;
  }
  int numColors = 0;
  int lutScaleLog = 0;
  int useBelowRangeColor = 0;
  int useAboveRangeColor = 0;
  int indexedMin = 0;
  simd_float4 belowColor = simd_make_float4(0, 0, 0, 1);
  simd_float4 aboveColor = simd_make_float4(1, 1, 1, 1);
  if (defaultGrayMap)
  {
    lutMode = 0;
  }
  else if (vtkLookupTable* table = vtkLookupTable::SafeDownCast(lut))
  {
    if (table->GetNumberOfColors() <= 0)
    {
      return false;
    }
    if (table->GetIndexedLookup())
    {
      int minValue = 0, denseWidth = 0;
      if (!ValidateIndexedLookupTable(table, minValue, denseWidth))
      {
        return false;
      }
      lutMode = 2;
      indexedMin = minValue;
      numColors = denseWidth;
      bool needLutUpload = (this->Internals->LutTexture == nil ||
        this->Internals->CachedLut != lut ||
        this->Internals->CachedLutMTime != lut->GetMTime() ||
        this->Internals->CachedLutColors != numColors ||
        this->Internals->CachedLutMode != lutMode ||
        this->Internals->CachedLutDenseWidth != denseWidth ||
        this->Internals->CachedLutIndexedMin != minValue);
      if (needLutUpload)
      {
        NSUInteger width = static_cast<NSUInteger>(denseWidth + 1);
        MTLTextureDescriptor* lutDesc = [[MTLTextureDescriptor alloc] init];
        lutDesc.textureType = MTLTextureType2D;
        lutDesc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        lutDesc.width = width;
        lutDesc.height = 1;
        lutDesc.mipmapLevelCount = 1;
        lutDesc.usage = MTLTextureUsageShaderRead;
        lutDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [device newTextureWithDescriptor:lutDesc];
        [lutDesc release];
        if (!tex)
        {
          return false;
        }
        unsigned char nanBytes[4];
        vtkLookupTable::GetColorAsUnsignedChars(table->GetNanColor(), nanBytes);
        unsigned char* pixels = new unsigned char[static_cast<size_t>(width) * 4];
        for (int k = 0; k < denseWidth; ++k)
        {
          const double scalar = static_cast<double>(minValue + k);
          const vtkIdType idx =
            table->GetAnnotatedValueIndexInternal(vtkVariant(scalar));
          const unsigned char* c = (idx < 0) ? nanBytes : table->GetPointer(idx);
          memcpy(pixels + static_cast<size_t>(k) * 4, c, 4);
        }
        memcpy(pixels + static_cast<size_t>(denseWidth) * 4, nanBytes, 4);
        MTLRegion reg = MTLRegionMake2D(0, 0, width, 1);
        [tex replaceRegion:reg mipmapLevel:0 withBytes:pixels bytesPerRow:width * 4];
        delete[] pixels;
        vtkMetalMRC::ReleaseAndNil(this->Internals->LutTexture);
        this->Internals->LutTexture = tex;
        this->Internals->CachedLut = lut;
        this->Internals->CachedLutMTime = lut->GetMTime();
        this->Internals->CachedLutColors = numColors;
        this->Internals->CachedLutMode = lutMode;
        this->Internals->CachedLutDenseWidth = denseWidth;
        this->Internals->CachedLutIndexedMin = minValue;
      }
    }
    else
    {
      lutMode = 1;
      const double* tableRange = table->GetTableRange();
      lutRange[0] = tableRange[0];
      lutRange[1] = tableRange[1];
      lutScaleLog = (table->GetScale() == VTK_SCALE_LOG10) ? 1 : 0;
      useBelowRangeColor = table->GetUseBelowRangeColor() ? 1 : 0;
      useAboveRangeColor = table->GetUseAboveRangeColor() ? 1 : 0;
      numColors = static_cast<int>(table->GetNumberOfColors());
      double below[4], above[4];
      table->GetBelowRangeColor(below);
      table->GetAboveRangeColor(above);
      ReadLUTColor(below, belowColor);
      ReadLUTColor(above, aboveColor);
      unsigned char* src = table->GetPointer(0);
      if (!src)
      {
        return false;
      }
      bool needLutUpload = (this->Internals->LutTexture == nil ||
        this->Internals->CachedLut != lut ||
        this->Internals->CachedLutMTime != lut->GetMTime() ||
        this->Internals->CachedLutColors != numColors ||
        this->Internals->CachedLutMode != lutMode);
      if (needLutUpload)
      {
        // LUT entries: [0] below color, [1..numColors] table colors, [numColors+1] above color.
        NSUInteger width = static_cast<NSUInteger>(numColors + 2);
        MTLTextureDescriptor* lutDesc = [[MTLTextureDescriptor alloc] init];
        lutDesc.textureType = MTLTextureType2D;
        lutDesc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        lutDesc.width = width;
        lutDesc.height = 1;
        lutDesc.mipmapLevelCount = 1;
        lutDesc.usage = MTLTextureUsageShaderRead;
        lutDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [device newTextureWithDescriptor:lutDesc];
        [lutDesc release];
        if (!tex)
        {
          return false;
        }
        unsigned char belowBytes[4], aboveBytes[4];
        vtkLookupTable::GetColorAsUnsignedChars(table->GetBelowRangeColor(), belowBytes);
        vtkLookupTable::GetColorAsUnsignedChars(table->GetAboveRangeColor(), aboveBytes);
        unsigned char* pixels = new unsigned char[width * 4];
        for (int c = 0; c < 4; ++c)
        {
          pixels[c] = table->GetUseBelowRangeColor() ? belowBytes[c] : src[c];
        }
        for (int i = 0; i < numColors; ++i)
        {
          for (int c = 0; c < 4; ++c)
          {
            pixels[(i + 1) * 4 + c] = src[i * 4 + c];
          }
        }
        for (int c = 0; c < 4; ++c)
        {
          pixels[(numColors + 1) * 4 + c] = table->GetUseAboveRangeColor()
            ? aboveBytes[c]
            : src[(numColors - 1) * 4 + c];
        }
        MTLRegion reg = MTLRegionMake2D(0, 0, width, 1);
        [tex replaceRegion:reg mipmapLevel:0 withBytes:pixels bytesPerRow:width * 4];
        delete[] pixels;
        vtkMetalMRC::ReleaseAndNil(this->Internals->LutTexture);
        this->Internals->LutTexture = tex;
        this->Internals->CachedLut = lut;
        this->Internals->CachedLutMTime = lut->GetMTime();
        this->Internals->CachedLutColors = numColors;
        this->Internals->CachedLutMode = lutMode;
        this->Internals->CachedLutDenseWidth = 0;
        this->Internals->CachedLutIndexedMin = 0;
      }
    }
  }
  else
  {
    // Any non-indexed vtkScalarsToColors (vtkColorTransferFunction, a custom
    // LUT, or the base gray ramp): bake it into a 1D RGBA texture over the
    // LUT's own range. The baked entries already include the LUT's global
    // alpha, so lutAlpha stays 1 and the shader does not apply it twice.
    const double* lutRangePtr = lut->GetRange();
    lutRange[0] = lutRangePtr[0];
    lutRange[1] = lutRangePtr[1];
    if (!(lutRange[1] > lutRange[0]) || !std::isfinite(lutRange[0]) ||
      !std::isfinite(lutRange[1]))
    {
      return false;
    }
    constexpr int kBakedColors = 4096;
    lutMode = 1;
    numColors = kBakedColors;
    vtkColorTransferFunction* ctf = vtkColorTransferFunction::SafeDownCast(lut);
    const bool bakedLog = ctf && ctf->GetScale() == VTK_CTF_LOG10 && lutRange[0] > 0.0;
    lutScaleLog = bakedLog ? 1 : 0;
    useBelowRangeColor = 0;
    useAboveRangeColor = 0;
    lutAlpha = 1.0;
    bool needLutUpload = (this->Internals->LutTexture == nil ||
      this->Internals->CachedLut != lut ||
      this->Internals->CachedLutMTime != lut->GetMTime() ||
      this->Internals->CachedLutColors != numColors ||
      this->Internals->CachedLutMode != lutMode);
    if (needLutUpload)
    {
      lut->Build();
      const NSUInteger width = static_cast<NSUInteger>(numColors + 2);
      MTLTextureDescriptor* lutDesc = [[MTLTextureDescriptor alloc] init];
      lutDesc.textureType = MTLTextureType2D;
      lutDesc.pixelFormat = MTLPixelFormatRGBA8Unorm;
      lutDesc.width = width;
      lutDesc.height = 1;
      lutDesc.mipmapLevelCount = 1;
      lutDesc.usage = MTLTextureUsageShaderRead;
      lutDesc.storageMode = MTLStorageModeShared;
      id<MTLTexture> tex = [device newTextureWithDescriptor:lutDesc];
      [lutDesc release];
      if (!tex)
      {
        return false;
      }
      std::vector<float> samples(width);
      const double span = lutRange[1] - lutRange[0];
      if (bakedLog)
      {
        const double log0 = std::log10(lutRange[0]);
        const double logSpan = std::log10(lutRange[1]) - log0;
        samples[0] = static_cast<float>(lutRange[0] * 0.1);
        for (int i = 0; i < numColors; ++i)
        {
          samples[static_cast<size_t>(i + 1)] = static_cast<float>(
            std::pow(10.0, log0 + (static_cast<double>(i) + 0.5) * logSpan / numColors));
        }
        samples[static_cast<size_t>(numColors + 1)] = static_cast<float>(lutRange[1] * 10.0);
      }
      else
      {
        samples[0] = static_cast<float>(lutRange[0] - span);
        for (int i = 0; i < numColors; ++i)
        {
          samples[static_cast<size_t>(i + 1)] = static_cast<float>(
            lutRange[0] + (static_cast<double>(i) + 0.5) * span / numColors);
        }
        samples[static_cast<size_t>(numColors + 1)] = static_cast<float>(lutRange[1] + span);
      }
      std::vector<unsigned char> pixels(static_cast<size_t>(width) * 4, 0);
      lut->MapScalarsThroughTable(
        samples.data(), pixels.data(), VTK_FLOAT, static_cast<int>(width), 1, VTK_RGBA);
      MTLRegion reg = MTLRegionMake2D(0, 0, width, 1);
      [tex replaceRegion:reg mipmapLevel:0 withBytes:pixels.data() bytesPerRow:width * 4];
      vtkMetalMRC::ReleaseAndNil(this->Internals->LutTexture);
      this->Internals->LutTexture = tex;
      this->Internals->CachedLut = lut;
      this->Internals->CachedLutMTime = lut->GetMTime();
      this->Internals->CachedLutColors = numColors;
      this->Internals->CachedLutMode = lutMode;
      this->Internals->CachedLutDenseWidth = 0;
      this->Internals->CachedLutIndexedMin = 0;
    }
  }
  if (!this->Internals->LutTexture)
  {
    // The fragment shader always declares the LUT texture/sampler arguments;
    // bind a 1x1 placeholder when mode 0 does not use them.
    MTLTextureDescriptor* d = [[MTLTextureDescriptor alloc] init];
    d.textureType = MTLTextureType2D;
    d.pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.width = 1;
    d.height = 1;
    d.mipmapLevelCount = 1;
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:d];
    [d release];
    if (!tex)
    {
      return false;
    }
    unsigned char white[4] = { 255, 255, 255, 255 };
    MTLRegion reg = MTLRegionMake2D(0, 0, 1, 1);
    [tex replaceRegion:reg mipmapLevel:0 withBytes:white bytesPerRow:4];
    this->Internals->LutTexture = tex;
  }

  // Pipeline / buffers.
  int sampleCount = renWin->GetEffectiveSampleCount();
  if (!this->Internals->LinearSampler || !this->Internals->NearestSampler ||
    !this->Internals->LinearRepeatSampler || !this->Internals->NearestRepeatSampler)
  {
    MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
    if (!this->Internals->LinearSampler)
    {
      this->Internals->LinearSampler = [device newSamplerStateWithDescriptor:sd];
    }
    sd.minFilter = MTLSamplerMinMagFilterNearest;
    sd.magFilter = MTLSamplerMinMagFilterNearest;
    if (!this->Internals->NearestSampler)
    {
      this->Internals->NearestSampler = [device newSamplerStateWithDescriptor:sd];
    }
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeRepeat;
    sd.tAddressMode = MTLSamplerAddressModeRepeat;
    sd.rAddressMode = MTLSamplerAddressModeRepeat;
    if (!this->Internals->LinearRepeatSampler)
    {
      this->Internals->LinearRepeatSampler = [device newSamplerStateWithDescriptor:sd];
    }
    sd.minFilter = MTLSamplerMinMagFilterNearest;
    sd.magFilter = MTLSamplerMinMagFilterNearest;
    if (!this->Internals->NearestRepeatSampler)
    {
      this->Internals->NearestRepeatSampler = [device newSamplerStateWithDescriptor:sd];
    }
    [sd release];
    if (!this->Internals->LinearSampler || !this->Internals->NearestSampler ||
      !this->Internals->LinearRepeatSampler || !this->Internals->NearestRepeatSampler)
    {
      return false;
    }
  }
  id<MTLLibrary> library = (id<MTLLibrary>)renWin->GetSharedShaderLibrary();
  if (!library)
  {
    return false;
  }
  int borderMode = 0;
  if (this->ImageReslice->GetMirror())
  {
    borderMode = 2;
  }
  else if (this->ImageReslice->GetWrap())
  {
    borderMode = 1;
  }
  const bool fastAffineSample = !warpEnabled && borderMode == 0 &&
    indexMatrix->GetElement(3, 0) == 0.0 && indexMatrix->GetElement(3, 1) == 0.0 &&
    indexMatrix->GetElement(3, 2) == 0.0 && indexMatrix->GetElement(3, 3) == 1.0;
  bool hasClipPlanes = false;
  if (vtkPlaneCollection* planes = this->GetClippingPlanes())
  {
    hasClipPlanes = planes->GetNumberOfItems() > 0;
  }
  const bool fastReslicePipeline =
    fullscreenPath && fastAffineSample && components == 1 && !hasClipPlanes;
  const int slabMode = this->ImageReslice->GetSlabMode();
  if (fullscreenPath)
  {
    if (!this->Internals->EnsurePipeline(
          device, library, sampleCount, writeColor, fastReslicePipeline, slabMode))
    {
      return false;
    }
  }
  else
  {
    if (!this->Internals->EnsureResamplePipeline(device, library) ||
      !this->Internals->EnsureQuadPipeline(device, library, sampleCount, writeColor))
    {
      return false;
    }
  }
  this->Internals->EnsureDepthStates(device);
  if (!this->Internals->UniformBuffer)
  {
    this->Internals->UniformBuffer =
      [device newBufferWithLength:sizeof(MPRResliceUniforms)
                          options:MTLResourceStorageModeShared];
    if (!this->Internals->UniformBuffer)
    {
      return false;
    }
  }
  if (!fullscreenPath && !this->Internals->ResampleUniformBuffer)
  {
    this->Internals->ResampleUniformBuffer =
      [device newBufferWithLength:sizeof(MPRResliceUniforms)
                          options:MTLResourceStorageModeShared];
    if (!this->Internals->ResampleUniformBuffer)
    {
      return false;
    }
  }
  if (!fullscreenPath && !this->Internals->Pass2VertexBuffer)
  {
    this->Internals->Pass2VertexBuffer =
      [device newBufferWithLength:32 * 3 * sizeof(MPRReslicePass2Vertex)
                          options:MTLResourceStorageModeShared];
    if (!this->Internals->Pass2VertexBuffer)
    {
      return false;
    }
  }

  // Viewport/tile info (window coords: VTK lower-left, Metal top-left).
  int tileOrigin[2], tileSize[2];
  ren->GetTiledSizeAndOrigin(&tileSize[0], &tileSize[1], &tileOrigin[0], &tileOrigin[1]);
  int* winSize = renWin->GetSize();
  float drawableH = static_cast<float>(winSize[1]);
  // Convert VTK top-left? GetTiledSizeAndOrigin origin is lower-left in window pixels;
  // cached vtkMetalCamera viewport stores Metal top-left origin. Use same convention.
  float metalOriginX = static_cast<float>(tileOrigin[0]);
  float metalOriginY = drawableH - static_cast<float>(tileOrigin[1] + tileSize[1]);
  int outExt[6];
  this->ImageReslice->GetOutputExtent(outExt);
  int outXSize = outExt[1] - outExt[0] + 1;
  int outYSize = outExt[3] - outExt[2] + 1;
  if (!fullscreenPath && !this->Internals->EnsureResampleTargets(device, outXSize, outYSize))
  {
    return false;
  }

  MPRResliceUniforms u;
  memset(&u, 0, sizeof(u));
  u.outputToInput = outputToInputSimd;
  u.outputIndexToClip = outputIndexToClipSimd;
  const double slabSpacingFraction = this->ImageReslice->GetSlabSliceSpacingFraction();
  u.slabStep = simd_make_float4(
    static_cast<float>(indexMatrix->GetElement(0, 2) * slabSpacingFraction),
    static_cast<float>(indexMatrix->GetElement(1, 2) * slabSpacingFraction),
    static_cast<float>(indexMatrix->GetElement(2, 2) * slabSpacingFraction),
    static_cast<float>(indexMatrix->GetElement(3, 2) * slabSpacingFraction));
  u.volumeDims = simd_make_float4(
    static_cast<float>(dims[0]), static_cast<float>(dims[1]), static_cast<float>(dims[2]), 0.0f);
  int slabCount = this->ImageReslice->GetSlabNumberOfSlices();
  if (slabCount < 1)
  {
    slabCount = 1;
  }
  u.params = simd_make_float4(static_cast<float>(slabCount),
    static_cast<float>(slabMode),
    static_cast<float>(this->ImageReslice->GetSlabTrapezoidIntegration() ? 1 : 0),
    static_cast<float>(this->ImageReslice->GetScalarScale()));
  const bool useImageResliceBorder = fullscreenPath
    ? this->Border != 0
    : this->ImageReslice->GetBorder() != 0;
  float borderTol = useImageResliceBorder
    ? static_cast<float>(this->ImageReslice->GetBorderThickness())
    : 7.62939453125e-06f;
  bool nearest = (property->GetInterpolationType() == VTK_NEAREST_INTERPOLATION) ||
    (this->ImageReslice->GetInterpolationMode() == VTK_RESLICE_NEAREST);
  u.sampling = simd_make_float4(nearest ? 1.0f : 0.0f, borderTol,
    this->Internals->ScalarBias, static_cast<float>(property->GetOpacity()));
  u.textureInfo = simd_make_float4(this->Internals->ScalarScale,
    static_cast<float>(this->ImageReslice->GetScalarShift()), 0.0f, 0.0f);
  u.lutInfo = simd_make_float4(static_cast<float>(lutMode),
    static_cast<float>(lutRange[0]), static_cast<float>(lutRange[1]),
    static_cast<float>(lutAlpha));
  u.lutInfo2 = simd_make_float4(static_cast<float>(numColors),
    static_cast<float>(useBelowRangeColor), static_cast<float>(lutScaleLog),
    static_cast<float>(useAboveRangeColor));
  u.lutBelow = belowColor;
  u.lutAbove = aboveColor;
  u.viewportInfo = simd_make_float4(metalOriginX, metalOriginY,
    static_cast<float>(tileSize[0]), static_cast<float>(tileSize[1]));
  u.outputInfo = simd_make_float4(static_cast<float>(outXSize), static_cast<float>(outYSize),
    1.0f, static_cast<float>(borderMode));
  u.quadInfo = simd_make_float4(0.0f, 0.0f, fastAffineSample ? 1.0f : 0.0f, 0.0f);
  u.textureInfo2 = simd_make_float4(static_cast<float>(inputExtent[0]),
    static_cast<float>(inputExtent[2]), static_cast<float>(inputExtent[4]),
    static_cast<float>(components));
  u.lutInfo3 = simd_make_float4(static_cast<float>(indexedMin), 0.0f, 0.0f, 0.0f);
  if (warpEnabled)
  {
    u.warpScale = simd_make_float4(this->Internals->WarpScale[0],
      this->Internals->WarpScale[1], this->Internals->WarpScale[2], 1.0f);
    u.warpOffset = simd_make_float4(this->Internals->WarpOffset[0],
      this->Internals->WarpOffset[1], this->Internals->WarpOffset[2], 0.0f);
  }
  else
  {
    u.warpScale = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u.warpOffset = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  MPRResliceClipPlanes clip;
  memset(&clip, 0, sizeof(clip));
  if (vtkPlaneCollection* planes = this->GetClippingPlanes())
  {
    int n = 0;
    planes->InitTraversal();
    vtkPlane* plane = nullptr;
    while ((plane = planes->GetNextItem()) != nullptr && n < 6)
    {
      double originW[3], normalW[3];
      plane->GetOrigin(originW);
      plane->GetNormal(normalW);
      double normalO[3] = { 0.0, 0.0, 0.0 };
      double offset = 0.0;
      for (int r = 0; r < 3; ++r)
      {
        for (int c = 0; c < 3; ++c)
        {
          normalO[c] += outputIndexToWorld->GetElement(r, c) * normalW[r];
        }
        offset += outputIndexToWorld->GetElement(r, 3) * normalW[r];
      }
      offset -= normalW[0] * originW[0] + normalW[1] * originW[1] + normalW[2] * originW[2];
      const double norm =
        std::sqrt(normalO[0] * normalO[0] + normalO[1] * normalO[1] + normalO[2] * normalO[2]);
      if (norm > 1e-12)
      {
        clip.planes[n] = simd_make_float4(static_cast<float>(normalO[0] / norm),
          static_cast<float>(normalO[1] / norm), static_cast<float>(normalO[2] / norm),
          static_cast<float>(offset / norm));
        ++n;
      }
    }
    clip.numClipPlanes = n;
  }
  u.clipPlanes = clip;

  if (!this->Internals->WarpTexture)
  {
    MTLTextureDescriptor* wd = [[MTLTextureDescriptor alloc] init];
    wd.textureType = MTLTextureType3D;
    wd.pixelFormat = MTLPixelFormatRGBA32Float;
    wd.width = 1;
    wd.height = 1;
    wd.depth = 1;
    wd.usage = MTLTextureUsageShaderRead;
    wd.storageMode = MTLStorageModeShared;
    id<MTLTexture> warpTex = [device newTextureWithDescriptor:wd];
    [wd release];
    if (!warpTex)
    {
      return false;
    }
    float zero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    MTLRegion region = MTLRegionMake3D(0, 0, 0, 1, 1, 1);
    [warpTex replaceRegion:region mipmapLevel:0 slice:0 withBytes:zero bytesPerRow:16 bytesPerImage:16];
    this->Internals->WarpTexture = warpTex;
    this->Internals->WarpTextureIsPlaceholder = true;
  }

  id<MTLSamplerState> volumeSampler = nullptr;
  if (borderMode == 1)
  {
    volumeSampler = nearest ? this->Internals->NearestRepeatSampler
                            : this->Internals->LinearRepeatSampler;
  }
  else
  {
    volumeSampler = nearest ? this->Internals->NearestSampler
                            : this->Internals->LinearSampler;
  }
  id<MTLSamplerState> lutSampler = this->Internals->NearestSampler;

  if (fullscreenPath)
  {
    memcpy([this->Internals->UniformBuffer contents], &u, sizeof(u));
    id<MTLRenderPipelineState> pipeline = nullptr;
    if (fastReslicePipeline)
    {
      const int fastMode = std::clamp(slabMode, 0, 3);
      pipeline = writeColor ? this->Internals->FastPipeline[fastMode]
                            : this->Internals->FastDepthOnlyPipeline[fastMode];
    }
    else
    {
      pipeline =
        writeColor ? this->Internals->Pipeline : this->Internals->DepthOnlyPipeline;
    }
    [encoder setRenderPipelineState:pipeline];
    if (writeDepth)
    {
      [encoder setDepthStencilState:this->Internals->OpaqueDepthState];
    }
    else
    {
      [encoder setDepthStencilState:this->Internals->ReadOnlyDepthState];
    }
    [encoder setCullMode:MTLCullModeNone];
    [encoder setFragmentBuffer:this->Internals->UniformBuffer offset:0 atIndex:0];
    [encoder setFragmentTexture:this->Internals->VolumeTexture atIndex:0];
    if (this->Internals->LutTexture)
    {
      [encoder setFragmentTexture:this->Internals->LutTexture atIndex:1];
    }
    [encoder setFragmentTexture:this->Internals->WarpTexture atIndex:2];
    [encoder setFragmentSamplerState:volumeSampler atIndex:0];
    [encoder setFragmentSamplerState:lutSampler atIndex:1];
    [encoder setFragmentSamplerState:this->Internals->LinearSampler atIndex:2];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (!writeDepth)
    {
      [encoder setDepthStencilState:this->Internals->OpaqueDepthState];
    }
    return true;
  }

  // Off-screen resample pass matching vtkImageResliceMapper's off/texture path.
  MPRResliceUniforms pass1 = u;
  pass1.viewportInfo =
    simd_make_float4(0.0f, 0.0f, static_cast<float>(outXSize), static_cast<float>(outYSize));
  pass1.quadInfo = simd_make_float4(1.0f, separateOff ? 1.0f : 0.0f, 0.0f, 0.0f);
  memcpy([this->Internals->ResampleUniformBuffer contents], &pass1, sizeof(pass1));

  id<MTLCommandBuffer> resampleCmd = [queue commandBuffer];
  if (!resampleCmd)
  {
    return false;
  }
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = this->Internals->ResampleTexture;
  rp.colorAttachments[0].loadAction = MTLLoadActionClear;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
  rp.depthAttachment.texture = this->Internals->ResampleDepthTexture;
  rp.depthAttachment.loadAction = MTLLoadActionClear;
  rp.depthAttachment.storeAction = MTLStoreActionDontCare;
  rp.depthAttachment.clearDepth = 1.0;
  id<MTLRenderCommandEncoder> resampleEncoder =
    [resampleCmd renderCommandEncoderWithDescriptor:rp];
  if (!resampleEncoder)
  {
    [resampleCmd commit];
    return false;
  }
  [resampleEncoder setRenderPipelineState:this->Internals->ResamplePipeline];
  [resampleEncoder setDepthStencilState:this->Internals->ReadOnlyDepthState];
  [resampleEncoder setCullMode:MTLCullModeNone];
  [resampleEncoder setFragmentBuffer:this->Internals->ResampleUniformBuffer offset:0 atIndex:0];
  [resampleEncoder setFragmentTexture:this->Internals->VolumeTexture atIndex:0];
  if (this->Internals->LutTexture)
  {
    [resampleEncoder setFragmentTexture:this->Internals->LutTexture atIndex:1];
  }
  [resampleEncoder setFragmentTexture:this->Internals->WarpTexture atIndex:2];
  [resampleEncoder setFragmentSamplerState:volumeSampler atIndex:0];
  [resampleEncoder setFragmentSamplerState:lutSampler atIndex:1];
  [resampleEncoder setFragmentSamplerState:this->Internals->LinearSampler atIndex:2];
  [resampleEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [resampleEncoder endEncoding];
  [resampleCmd commit];

  vtkPoints* polygon = this->GetPolygonPoints();
  const vtkIdType numPolygonPoints = polygon ? polygon->GetNumberOfPoints() : 0;
  if (numPolygonPoints < 3 || numPolygonPoints > 32)
  {
    return true;
  }
  double imageOrigin[4] = { outOrigin[0], outOrigin[1], outOrigin[2], 1.0 };
  double sliceOrigin[4];
  this->DataToSliceMatrix->MultiplyPoint(imageOrigin, sliceOrigin);
  const double invW = (sliceOrigin[3] != 0.0) ? 1.0 / sliceOrigin[3] : 1.0;
  sliceOrigin[0] *= invW;
  sliceOrigin[1] *= invW;
  sliceOrigin[2] *= invW;
  std::vector<MPRReslicePass2Vertex> vertices;
  vertices.reserve(static_cast<size_t>(numPolygonPoints - 2) * 3);
  auto addVertex = [&](vtkIdType pointId) {
    double p[3];
    polygon->GetPoint(pointId, p);
    const float ix = static_cast<float>((p[0] - sliceOrigin[0]) / outSpacing[0]);
    const float iy = static_cast<float>((p[1] - sliceOrigin[1]) / outSpacing[1]);
    simd_float4 clip = simd_mul(outputIndexToClipSimd, simd_make_float4(ix, iy, 0.0f, 1.0f));
    MPRReslicePass2Vertex v;
    v.position = clip;
    v.texCoord = simd_make_float2((ix + 0.5f) / static_cast<float>(outXSize),
      (static_cast<float>(outYSize) - 0.5f - iy) / static_cast<float>(outYSize));
    v.outIdx = simd_make_float2(ix, iy);
    vertices.push_back(v);
  };
  for (vtkIdType i = 1; i + 1 < numPolygonPoints; ++i)
  {
    addVertex(0);
    addVertex(i);
    addVertex(i + 1);
  }
  memcpy([this->Internals->Pass2VertexBuffer contents], vertices.data(),
    vertices.size() * sizeof(MPRReslicePass2Vertex));

  memcpy([this->Internals->UniformBuffer contents], &u, sizeof(u));
  id<MTLRenderPipelineState> quadPipeline =
    writeColor ? this->Internals->QuadPipeline : this->Internals->QuadDepthOnlyPipeline;
  [encoder setRenderPipelineState:quadPipeline];
  if (writeDepth)
  {
    [encoder setDepthStencilState:this->Internals->OpaqueDepthState];
  }
  else
  {
    [encoder setDepthStencilState:this->Internals->ReadOnlyDepthState];
  }
  [encoder setCullMode:MTLCullModeNone];
  [encoder setVertexBuffer:this->Internals->Pass2VertexBuffer offset:0 atIndex:0];
  [encoder setFragmentBuffer:this->Internals->UniformBuffer offset:0 atIndex:0];
  [encoder setFragmentTexture:this->Internals->ResampleTexture atIndex:0];
  bool quadNearest = (property->GetInterpolationType() == VTK_NEAREST_INTERPOLATION);
  id<MTLSamplerState> quadSampler =
    quadNearest ? this->Internals->NearestSampler : this->Internals->LinearSampler;
  [encoder setFragmentSamplerState:quadSampler atIndex:0];
  [encoder drawPrimitives:MTLPrimitiveTypeTriangle
              vertexStart:0
              vertexCount:static_cast<NSUInteger>(vertices.size())];
  if (!writeDepth)
  {
    [encoder setDepthStencilState:this->Internals->OpaqueDepthState];
  }
  return true;
}

//------------------------------------------------------------------------------
void vtkMetalImageResliceMapper::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
}

VTK_ABI_NAMESPACE_END
