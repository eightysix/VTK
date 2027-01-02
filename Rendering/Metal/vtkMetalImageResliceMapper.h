// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause
/**
 * @class   vtkMetalImageResliceMapper
 * @brief   vtkImageResliceMapper override for the Metal rendering backend.
 *
 * GPU reslice path for MPR: samples the 3D volume texture directly on the GPU
 * using the CPU mapper's reslice index matrix and slab sampling geometry, then
 * applies the same lookup table / window-level mapping as
 * vtkImageResliceToColors. Supports scalar and 2-4 component data, common scalar
 * types, slab modes, clipping planes, nonzero extents, separate window/level,
 * linear/log/indexed lookup tables, arbitrary vtkScalarsToColors transfer
 * functions (baked on upload), scalar shift/scale, wrap/mirror border modes,
 * affine or perspective ResliceAxes and homogeneous ResliceTransform settings,
 * nonlinear ResliceTransform warps (baked into a GPU lookup texture when the
 * axes are affine; nonlinear plus perspective axes falls back to the CPU),
 * ResampleToScreenPixels on/off with AutoAdjustImageQuality and
 * ImageSampleFactor, and vtkImageStack color/depth/matte passes without
 * backing. Stencil inputs, streaming, cubic/BSpline or custom interpolators
 * fall back to the CPU path. Float volumes are stored privately on the GPU
 * with a shared staging-buffer blit; scalar float volumes whose quantized step
 * is sub-LUT-bin are compacted to R16Unorm to halve GPU memory (set
 * VTK_METAL_RESLICE_NO_COMPACT_FLOAT=1 to force float32). Unsupported features
 * fall back to the CPU vtkImageResliceMapper implementation; the most recent
 * render outcome is reported by GetGPUUsedLastRender().
 */

#ifndef vtkMetalImageResliceMapper_h
#define vtkMetalImageResliceMapper_h

#include "vtkImageResliceMapper.h"
#include "vtkRenderingMetalModule.h" // for export macro

VTK_ABI_NAMESPACE_BEGIN

class vtkImageProperty;
class vtkImageSlice;
class vtkOverrideAttribute;
class vtkRenderer;

class VTKRENDERINGMETAL_EXPORT vtkMetalImageResliceMapper : public vtkImageResliceMapper
{
public:
  static vtkMetalImageResliceMapper* New();
  VTK_NEWINSTANCE
  static vtkOverrideAttribute* CreateOverrideAttributes();
  vtkTypeMacro(vtkMetalImageResliceMapper, vtkImageResliceMapper);
  void PrintSelf(ostream& os, vtkIndent indent) override;

  void Render(vtkRenderer* ren, vtkImageSlice* prop) override;
  void ReleaseGraphicsResources(vtkWindow*) override;
  double* GetBounds() override;
  void GetBounds(double bounds[6]) override { this->Superclass::GetBounds(bounds); }
  bool Update(int port) override;

  ///@{
  /**
   * Diagnostic: whether the most recent Render call used the GPU path.
   */
  bool GetGPUUsedLastRender() const { return this->GPUUsedLastRender; }
  bool IsGPUCompatible(vtkRenderer* ren, vtkImageSlice* prop);
  ///@}

protected:
  vtkMetalImageResliceMapper();
  ~vtkMetalImageResliceMapper() override;

  bool RenderGPU(vtkRenderer* ren, vtkImageSlice* prop);
  void SyncInputInformation();

private:
  bool GPUUsedLastRender = false;
  bool RenderInfoFresh = false;
  vtkMetalImageResliceMapper(const vtkMetalImageResliceMapper&) = delete;
  void operator=(const vtkMetalImageResliceMapper&) = delete;

  class vtkInternals;
  vtkInternals* Internals;
};

#define vtkMetalImageResliceMapper_OVERRIDE_ATTRIBUTES                                          \
  vtkMetalImageResliceMapper::CreateOverrideAttributes()

VTK_ABI_NAMESPACE_END
#endif // vtkMetalImageResliceMapper_h
