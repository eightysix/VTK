// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkMetalRenderWindow.h"

#include "vtkObjectFactory.h"
#include "vtkOverrideAttribute.h"
#include "vtkRenderer.h"
#include "vtkRendererCollection.h"
#include "vtkCommand.h"
#include "vtkUnsignedIntArray.h"
#include "vtkUnsignedCharArray.h"
#include "vtkFloatArray.h"
#include "vtkNew.h"
#include "vtkMetalShaders.h"
#include "vtkMetalProfiler.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <objc/runtime.h>
#if TARGET_OS_IOS
#import <UIKit/UIKit.h>
#endif

VTK_ABI_NAMESPACE_BEGIN

vtkStandardNewMacro(vtkMetalRenderWindow);

namespace
{
std::mutex gMetalSharedShaderLibraryMutex;
char kMetalSharedShaderLibraryAssociationKey;
}

//------------------------------------------------------------------------------
vtkOverrideAttribute* vtkMetalRenderWindow::CreateOverrideAttributes()
{
  return vtkOverrideAttribute::CreateAttributeChain("RenderingBackend", "Metal", nullptr);
}

//------------------------------------------------------------------------------
vtkMetalRenderWindow::vtkMetalRenderWindow() = default;

//------------------------------------------------------------------------------
vtkMetalRenderWindow::~vtkMetalRenderWindow()
{
  this->Finalize();
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
}

//------------------------------------------------------------------------------
bool vtkMetalRenderWindow::InitializeMetal()
{
  if (this->Initialized)
  {
    return true;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device)
    {
      vtkErrorMacro(<< "Failed to create Metal device");
      return false;
    }
    // MTLCreateSystemDefaultDevice returns +1 (Create rule); member owns it directly.
    this->MetalDevice = (void*)device;

    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue)
    {
      vtkErrorMacro(<< "Failed to create Metal command queue");
      [device release];
      this->MetalDevice = nullptr;
      return false;
    }
    this->MetalQueue = (void*)queue;
  }

  this->Initialized = true;
  return true;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::CreateMetalLayer()
{
  if (this->MetalLayer)
  {
    return;
  }

  @autoreleasepool
  {
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.device = (id<MTLDevice>)this->MetalDevice;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
#ifdef VTK_METAL_ENABLE_COLOR_READBACK
    // NO so the drawable texture can be blitted into the shared color-copy
    // texture used for CPU read-back (GetPixelData / image regression tests).
    layer.framebufferOnly = NO;
#else
    // Production default: lets the system optimize the drawable (it is only
    // ever presented, never read back).
    layer.framebufferOnly = YES;
#endif
    layer.opaque = NO;
#if TARGET_OS_IOS
    layer.contentsScale = [UIScreen mainScreen].nativeScale;
#else
    layer.contentsScale = 1.0;
#endif

    CGFloat w = (this->Size[0] > 0) ? this->Size[0] : 300;
    CGFloat h = (this->Size[1] > 0) ? this->Size[1] : 300;
    layer.drawableSize = CGSizeMake(w, h);

    this->MetalLayer = (void*)layer;
    CFRetain((CFTypeRef)layer);
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::Initialize()
{
  if (this->Initialized)
  {
    return;
  }

  this->InitializeMetal();
  this->CreateMetalLayer();

  this->Superclass::Initialize();
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetSharedShaderLibrary()
{
  @autoreleasepool
  {
    id<MTLLibrary> lib = (id<MTLLibrary>)this->SharedShaderLibrary.load(std::memory_order_acquire);
    if (lib)
    {
      return (void*)lib;
    }

    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    if (!device)
    {
      vtkErrorMacro(<< "Cannot compile shader library: Metal device is null");
      return nullptr;
    }

    std::lock_guard<std::mutex> lock(gMetalSharedShaderLibraryMutex);
    lib = (id<MTLLibrary>)this->SharedShaderLibrary.load(std::memory_order_relaxed);
    if (lib)
    {
      return (void*)lib;
    }

    lib = (id<MTLLibrary>)objc_getAssociatedObject(
      device, &kMetalSharedShaderLibraryAssociationKey);
    if (lib)
    {
      [lib retain];
    }
    else
    {
      NSString* source = [NSString stringWithUTF8String:vtkMetalShaders];
      NSError* error = nil;
      lib = [device newLibraryWithSource:source options:nil error:&error];
      if (!lib)
      {
        vtkErrorMacro(<< "Failed to compile shared shader library: "
                      << [[error localizedDescription] UTF8String]);
        return nullptr;
      }
      objc_setAssociatedObject(device, &kMetalSharedShaderLibraryAssociationKey, lib,
        OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    this->SharedShaderLibrary.store((void*)lib, std::memory_order_release);
    return (void*)lib;
  }
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetShaderLibraryForSource(const std::string& source)
{
  auto it = this->CustomShaderLibraries.find(source);
  if (it != this->CustomShaderLibraries.end())
  {
    return it->second;
  }

  id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
  if (!device)
  {
    vtkErrorMacro(<< "Cannot compile custom shader library: Metal device is null");
    return nullptr;
  }

  NSError* error = nil;
  NSString* nsSource = [NSString stringWithUTF8String:source.c_str()];
  id<MTLLibrary> lib = [device newLibraryWithSource:nsSource options:nil error:&error];
  if (!lib)
  {
    vtkErrorMacro(<< "Failed to compile custom shader library: "
                  << [[error localizedDescription] UTF8String]);
    return nullptr;
  }

  this->CustomShaderLibraries[source] = (void*)lib;
  return (void*)lib;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::Finalize()
{
  this->ReleaseDrawable();

  // Encoder is transient (managed by ARC in vtkMetalRenderer); the command
  // buffer is retained by SetCurrentCommandBuffer, so release it here.
  this->Encoder = nullptr;
  this->SetCurrentCommandBuffer(nullptr);

  if (this->RenderCompletionCallback)
  {
    [(id)this->RenderCompletionCallback release];
    this->RenderCompletionCallback = nullptr;
  }

  if (this->DepthTexture)
  {
    [(id)this->DepthTexture release];
    this->DepthTexture = nullptr;
  }

  if (this->IdsTexture)
  {
    [(id)this->IdsTexture release];
    this->IdsTexture = nullptr;
  }

  if (this->ColorCopyTexture)
  {
    [(id)this->ColorCopyTexture release];
    this->ColorCopyTexture = nullptr;
  }

  if (this->DepthCopyTexture)
  {
    [(id)this->DepthCopyTexture release];
    this->DepthCopyTexture = nullptr;
  }

#ifdef VTK_METAL_ENABLE_OFFSCREEN_TARGET
  if (this->OffscreenColorTexture)
  {
    [(id)this->OffscreenColorTexture release];
    this->OffscreenColorTexture = nullptr;
  }
  this->OffscreenColorTextureShared = false;
#endif
  this->ColorReadbackFromOffscreen = false;

  this->DestroyMultisampleAttachments();

  this->ReleaseBoundTextures();

  // Exchange publishes nullptr (release) so a concurrent getter's acquire load
  // never observes a library that is being torn down; then release the old one.
  id<MTLLibrary> sharedLib = (id<MTLLibrary>)this->SharedShaderLibrary.exchange(
    nullptr, std::memory_order_acq_rel);
  if (sharedLib)
  {
    [sharedLib release];
  }

  for (auto& kv : this->CustomShaderLibraries)
  {
    [(id)kv.second release];
  }
  this->CustomShaderLibraries.clear();

  if (this->MetalLayer)
  {
    [(id)this->MetalLayer release];
    this->MetalLayer = nullptr;
  }

  if (this->MetalQueue)
  {
    [(id)this->MetalQueue release];
    this->MetalQueue = nullptr;
  }

  if (this->MetalDevice)
  {
    [(id)this->MetalDevice release];
    this->MetalDevice = nullptr;
  }

  this->Initialized = false;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::SetBoundTexture(int unit, void* texture)
{
  auto it = this->BoundTextures.find(unit);
  id<MTLTexture> old = it != this->BoundTextures.end() ? (__bridge id<MTLTexture>)it->second : nil;

  if (texture)
  {
    id<MTLTexture> newTex = (__bridge id<MTLTexture>)texture;
    if (old != newTex)
    {
      [newTex retain];
      [old release];
      this->BoundTextures[unit] = texture;
    }
  }
  else if (old)
  {
    [old release];
    this->BoundTextures.erase(unit);
  }
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetBoundTexture(int unit)
{
  auto it = this->BoundTextures.find(unit);
  return it != this->BoundTextures.end() ? it->second : nullptr;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::ReleaseBoundTextures()
{
  for (auto& kv : this->BoundTextures)
  {
    [(__bridge id)kv.second release];
  }
  this->BoundTextures.clear();
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::Start()
{
  if (!this->Initialized)
  {
    this->Initialize();
  }
}

//------------------------------------------------------------------------------
bool vtkMetalRenderWindow::AcquireDrawable()
{
  if (this->CurrentDrawable)
  {
    if (!this->DrawablePresented)
    {
      return true;
    }
    // The current drawable was already presented this frame; it can no longer
    // be rendered into, so release it and acquire a fresh one.
    this->ReleaseDrawable();
  }

  @autoreleasepool
  {
    CAMetalLayer* layer = (CAMetalLayer*)this->MetalLayer;
    if (!layer)
    {
      return false;
    }

    id<CAMetalDrawable> drawable = nil;
    {
      vtkMetalProfileScope nextDrawableScope(VTK_METAL_PROFILE_NEXT_DRAWABLE);
      vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_NEXT_DRAWABLE_CALLS, 1);
      drawable = [layer nextDrawable];
    }
    if (!drawable)
    {
      vtkMetalProfilerAddCounter(VTK_METAL_COUNTER_NEXT_DRAWABLE_NIL, 1);
      return false;
    }
    this->CurrentDrawable = (void*)drawable;
    this->DrawablePresented = false;
    CFRetain((CFTypeRef)drawable);
  }
  return true;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::ReleaseDrawable()
{
  if (this->CurrentDrawable)
  {
    [(id)this->CurrentDrawable release];
    this->CurrentDrawable = nullptr;
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::RecreateDepthTexture()
{
  if (this->DepthTexture)
  {
    [(id)this->DepthTexture release];
    this->DepthTexture = nullptr;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                   width:this->Size[0]
                                                                                  height:this->Size[1]
                                                                               mipmapped:NO];
    // ShaderRead allows the volume mapper to sample scene depth for early
    // ray termination (depth buffer occlusion).
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;

    // newTextureWithDescriptor returns +1 (new rule); member owns it directly.
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    this->DepthTexture = (void*)tex;
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::RecreateIdsTexture()
{
  if (this->IdsTexture)
  {
    [(id)this->IdsTexture release];
    this->IdsTexture = nullptr;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                                    width:this->Size[0]
                                                                                   height:this->Size[1]
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModeShared;

    // newTextureWithDescriptor returns +1 (new rule); member owns it directly.
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    this->IdsTexture = (void*)tex;
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::RecreateColorCopyTexture()
{
#ifdef VTK_METAL_ENABLE_COLOR_READBACK
  if (this->ColorCopyTexture)
  {
    [(id)this->ColorCopyTexture release];
    this->ColorCopyTexture = nullptr;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:this->Size[0]
                                                                                  height:this->Size[1]
                                                                               mipmapped:NO];
    // Shared storage allows synchronous CPU reads via getBytes after the GPU
    // frame completes. RenderTarget/ShaderRead usage keeps it a valid blit
    // destination.
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;

    // newTextureWithDescriptor returns +1 (new rule); member owns it directly.
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    this->ColorCopyTexture = (void*)tex;
  }
#endif
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::RecreateDepthCopyTexture()
{
#ifdef VTK_METAL_ENABLE_COLOR_READBACK
  if (this->DepthCopyTexture)
  {
    [(id)this->DepthCopyTexture release];
    this->DepthCopyTexture = nullptr;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    if (!device)
    {
      return;
    }
    MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                         width:this->Size[0]
                                                        height:this->Size[1]
                                                     mipmapped:NO];
    // Shared storage allows synchronous CPU reads via getBytes after the GPU
    // frame completes. RenderTarget/ShaderRead/ShaderWrite usage makes it a
    // valid blit (and MSAA resolve) destination.
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModeShared;

    // newTextureWithDescriptor returns +1 (new rule); member owns it directly.
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    this->DepthCopyTexture = (void*)tex;
  }
#endif
}

//------------------------------------------------------------------------------
#ifdef VTK_METAL_ENABLE_OFFSCREEN_TARGET
void vtkMetalRenderWindow::RecreateOffscreenColorTexture()
{
  if (this->OffscreenColorTexture)
  {
    [(id)this->OffscreenColorTexture release];
    this->OffscreenColorTexture = nullptr;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:this->Size[0]
                                                                                  height:this->Size[1]
                                                                               mipmapped:NO];
    // RenderTarget/ShaderRead usage matches the drawable texture so all passes
    // accept it as a color attachment. Shared storage is used when CPU color
    // read-back is enabled so snapshots read the target directly without a
    // private-to-shared blit; benchmark-only offscreen windows stay private.
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    const bool shared = this->GetColorReadbackEnabled();
    desc.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;

    // newTextureWithDescriptor returns +1 (new rule); member owns it directly.
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    this->OffscreenColorTexture = (void*)tex;
    this->OffscreenColorTextureShared = shared;
  }
}
#endif

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetEffectiveSampleCount()
{
  int requested = (this->MultiSamples > 1) ? this->MultiSamples : 1;
  if (requested <= 1)
  {
    return 1;
  }

  id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
  if (!device)
  {
    // Device not created yet; be conservative so texture creation never
    // requests an unsupported sample count.
    return 4;
  }

  // Metal validates the sample count when the multisample texture is created
  // and aborts on an unsupported value, so clamp to the device's maximum.
  // The Apple GPU family supports only 1/2/4 samples; discrete Mac GPUs
  // typically support up to 8.
  bool appleGpu = false;
  if (@available(macOS 10.15, iOS 13.0, *))
  {
    appleGpu = [device supportsFamily:MTLGPUFamilyApple1];
  }
  else
  {
    appleGpu = true;
  }
  int maxSamples = appleGpu ? 4 : 8;

  return (requested < maxSamples) ? requested : maxSamples;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::CreateMultisampleAttachments()
{
  int sampleCount = this->GetEffectiveSampleCount();
  if (sampleCount <= 1)
  {
    return;
  }

  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    if (!device)
    {
      return;
    }

    // --- Multisampled color attachment (BGRA8Unorm, matching the drawable) ---
    {
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = MTLTextureType2DMultisample;
      desc.pixelFormat = MTLPixelFormatBGRA8Unorm;
      desc.width = this->Size[0];
      desc.height = this->Size[1];
      desc.mipmapLevelCount = 1;
      desc.sampleCount = sampleCount;
      desc.usage = MTLTextureUsageRenderTarget;
      desc.storageMode = MTLStorageModePrivate;

      id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
      [desc release];
      if (tex)
      {
        this->MultisampleColorTexture = (void*)tex;
      }
    }

    // --- Multisampled depth attachment (Depth32Float) ---
    {
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = MTLTextureType2DMultisample;
      desc.pixelFormat = MTLPixelFormatDepth32Float;
      desc.width = this->Size[0];
      desc.height = this->Size[1];
      desc.mipmapLevelCount = 1;
      desc.sampleCount = sampleCount;
      desc.usage = MTLTextureUsageRenderTarget;
      desc.storageMode = MTLStorageModePrivate;

      id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
      [desc release];
      if (tex)
      {
        this->MultisampleDepthTexture = (void*)tex;
      }
    }
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::DestroyMultisampleAttachments()
{
  if (this->MultisampleColorTexture)
  {
    [(id)this->MultisampleColorTexture release];
    this->MultisampleColorTexture = nullptr;
  }
  if (this->MultisampleDepthTexture)
  {
    [(id)this->MultisampleDepthTexture release];
    this->MultisampleDepthTexture = nullptr;
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::Render()
{
  if (!this->Initialized)
  {
    this->Initialize();
  }

  this->FrameRendererIndex = 0;
  this->DrawablePresented = false;

  // Mirror vtkRenderWindow::Render(): if SetSize has not been called yet,
  // default to a reasonable size so the depth/color textures created below
  // match the viewport of the very first frame. Without this, the first
  // frame renders with a nil DepthTexture and OIT falls back to standard
  // transparency.
  if (0 == this->Size[0] && 0 == this->Size[1])
  {
    this->SetSize(300, 300);
  }

  if (this->Size[0] > 0 && this->Size[1] > 0)
  {
    @autoreleasepool
    {
      id<MTLTexture> depthTex = (id<MTLTexture>)this->DepthTexture;
      if (!depthTex || depthTex.width != (NSUInteger)this->Size[0] ||
          depthTex.height != (NSUInteger)this->Size[1])
      {
        this->RecreateDepthTexture();
      }

      // The window-sized RGBA32Uint picking-ID texture stays available so the
      // renderer can keep the pass/pipeline attachments consistent on every
      // frame (see vtkMetalRenderer::DeviceRender). Its per-frame clear+store
      // cost is skipped outside hardware-selection renders (DontCare actions),
      // so it is only exercised when a vtkHardwareSelector is active.
      id<MTLTexture> idsTex = (id<MTLTexture>)this->IdsTexture;
      if (!idsTex || idsTex.width != (NSUInteger)this->Size[0] ||
          idsTex.height != (NSUInteger)this->Size[1])
      {
        this->RecreateIdsTexture();
      }

#ifdef VTK_METAL_ENABLE_OFFSCREEN_TARGET
      if (this->GetUseOffScreenBuffers())
      {
        id<MTLTexture> offscreenTex = (id<MTLTexture>)this->OffscreenColorTexture;
        const bool wantShared = this->GetColorReadbackEnabled();
        if (!offscreenTex || offscreenTex.width != (NSUInteger)this->Size[0] ||
            offscreenTex.height != (NSUInteger)this->Size[1] ||
            this->OffscreenColorTextureShared != wantShared)
        {
          this->RecreateOffscreenColorTexture();
        }
      }
#endif

      bool directOffscreenReadback = false;
#ifdef VTK_METAL_ENABLE_OFFSCREEN_TARGET
      directOffscreenReadback = this->GetUseOffScreenBuffers() &&
        this->GetColorReadbackEnabled() && this->OffscreenColorTextureShared &&
        this->OffscreenColorTexture != nullptr;
#endif

#ifdef VTK_METAL_ENABLE_COLOR_READBACK
      if (this->GetColorReadbackEnabled() && !directOffscreenReadback)
      {
        id<MTLTexture> colorCopyTex = (id<MTLTexture>)this->ColorCopyTexture;
        if (!colorCopyTex || colorCopyTex.width != (NSUInteger)this->Size[0] ||
          colorCopyTex.height != (NSUInteger)this->Size[1])
        {
          this->RecreateColorCopyTexture();
        }
      }
      else if (this->ColorCopyTexture)
      {
        [(id)this->ColorCopyTexture release];
        this->ColorCopyTexture = nullptr;
      }

      if (this->GetDepthReadbackEnabled())
      {
        id<MTLTexture> depthCopyTex = (id<MTLTexture>)this->DepthCopyTexture;
        if (!depthCopyTex || depthCopyTex.width != (NSUInteger)this->Size[0] ||
          depthCopyTex.height != (NSUInteger)this->Size[1])
        {
          this->RecreateDepthCopyTexture();
        }
      }
      else if (this->DepthCopyTexture)
      {
        id<MTLTexture> depthCopyTex = (id<MTLTexture>)this->DepthCopyTexture;
        if (depthCopyTex.width != (NSUInteger)this->Size[0] ||
          depthCopyTex.height != (NSUInteger)this->Size[1])
        {
          [(id)this->DepthCopyTexture release];
          this->DepthCopyTexture = nullptr;
        }
      }
#endif


      // Recreate multisample attachments when size or sample count changes
      int effectiveSamples = this->GetEffectiveSampleCount();
      id<MTLTexture> msaaColorTex = (id<MTLTexture>)this->MultisampleColorTexture;
      bool needsMSAACreation = (effectiveSamples > 1) &&
        (!msaaColorTex || msaaColorTex.width != (NSUInteger)this->Size[0] ||
         msaaColorTex.height != (NSUInteger)this->Size[1] ||
         (int)msaaColorTex.sampleCount != effectiveSamples);
      if (needsMSAACreation)
      {
        this->DestroyMultisampleAttachments();
        this->CreateMultisampleAttachments();
      }
    }
  }

  this->ColorReadbackFromOffscreen = false;
  this->Superclass::Render();
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::Frame()
{
  this->Superclass::Frame();
  this->ReleaseDrawable();
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::End()
{
  this->Superclass::End();
}

//------------------------------------------------------------------------------
const char* vtkMetalRenderWindow::GetRenderingBackend()
{
  return "Metal";
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetGenericContext()
{
  return this->MetalDevice;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetGenericDisplayId()
{
  return this->MetalDevice;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetMetalLayer()
{
  return this->MetalLayer;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetMetalDevice()
{
  return this->MetalDevice;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetMetalQueue()
{
  return this->MetalQueue;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetCurrentRenderCommandEncoder()
{
  return this->Encoder;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::SetCurrentRenderCommandEncoder(void* encoder)
{
  this->Encoder = encoder;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetCurrentCommandBuffer()
{
  return this->CommandBuffer;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::SetCurrentCommandBuffer(void* commandBuffer)
{
  if (commandBuffer == this->CommandBuffer)
  {
    return;
  }

  @autoreleasepool
  {
    if (this->CommandBuffer)
    {
      CFRelease((CFTypeRef)this->CommandBuffer);
    }
    this->CommandBuffer = commandBuffer;
    if (commandBuffer)
    {
      // The renderer's ARC local is released when DeviceRender returns, so
      // retain the buffer here to keep it alive until the next frame (or
      // Finalize) replaces it. This makes WaitForCompletion() safe to call
      // after the frame's autorelease scope has drained.
      CFRetain((CFTypeRef)commandBuffer);
    }
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::SetRenderCompletionCallback(VTKRenderCompletionBlock block)
{
  if (this->RenderCompletionCallback)
  {
    [(id)this->RenderCompletionCallback release];
    this->RenderCompletionCallback = nullptr;
  }
  if (block)
  {
    this->RenderCompletionCallback = (void*)[block copy];
  }
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetCurrentDrawableTexture()
{
  if (this->CurrentDrawable)
  {
    id<CAMetalDrawable> drawable = (id<CAMetalDrawable>)this->CurrentDrawable;
    return (void*)drawable.texture;
  }
  return nullptr;
}

//------------------------------------------------------------------------------
void* vtkMetalRenderWindow::GetDepthTexture()
{
  return this->DepthTexture;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::SetSize(int width, int height)
{
  if (this->Size[0] != width || this->Size[1] != height)
  {
    this->Superclass::SetSize(width, height);

    @autoreleasepool
    {
      CAMetalLayer* layer = (CAMetalLayer*)this->MetalLayer;
      if (layer)
      {
        layer.drawableSize = CGSizeMake(width, height);
      }
    }

    this->Modified();
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::SetPosition(int x, int y)
{
  this->Superclass::SetPosition(x, y);
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::WaitForCompletion()
{
  @autoreleasepool
  {
    id<MTLCommandBuffer> buf = (id<MTLCommandBuffer>)this->CommandBuffer;
    if (buf)
    {
      // A command buffer that has not been committed (still being encoded,
      // e.g. a CPU-side readback requested mid-frame by a software volume
      // mapper) can never complete; waitUntilCompleted on it would block
      // forever. Only block on committed buffers.
      if (buf.status != MTLCommandBufferStatusNotEnqueued)
      {
        [buf waitUntilCompleted];
      }
    }
  }
}

//------------------------------------------------------------------------------
uint64_t vtkMetalRenderWindow::GetAllocatedSize()
{
  @autoreleasepool
  {
    id<MTLDevice> device = (id<MTLDevice>)this->MetalDevice;
    if (!device)
    {
      return 0;
    }
    return (uint64_t)device.currentAllocatedSize;
  }
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::GetIdsData(int x1, int y1, int x2, int y2,
                                       vtkUnsignedIntArray* data)
{
  if (!this->IdsTexture || !data)
  {
    return;
  }

  @autoreleasepool
  {
    id<MTLTexture> idsTex = (id<MTLTexture>)this->IdsTexture;
    const int texW = static_cast<int>(idsTex.width);
    const int texH = static_cast<int>(idsTex.height);

    const int xMin = std::min(x1, x2);
    const int yMin = std::min(y1, y2);
    const int xMax = std::max(x1, x2);
    const int yMax = std::max(y1, y2);

    const int width = xMax - xMin + 1;
    const int height = yMax - yMin + 1;
    if (width <= 0 || height <= 0)
    {
      return;
    }

    // The output mirrors the requested area in size, with out-of-texture
    // pixels zeroed. Keeping the buffer width equal to the area width
    // (x2 - x1 + 1) makes the stride the selector's Convert/GetPixelInformation
    // uses consistent with the buffer layout even when the area extends past
    // the window edge.
    data->SetNumberOfComponents(4);
    data->SetNumberOfTuples(width * height);
    uint32_t* dst = data->GetPointer(0);
    std::fill(dst, dst + width * height * 4, 0u);

    // Clip the texture read to the actual texture bounds.
    const int rxMin = std::max(0, xMin);
    const int ryMin = std::max(0, yMin);
    const int rxMax = std::min(texW - 1, xMax);
    const int ryMax = std::min(texH - 1, yMax);
    if (rxMax < rxMin || ryMax < ryMin)
    {
      return;
    }

    const int rw = rxMax - rxMin + 1;
    const int rh = ryMax - ryMin + 1;

    // Read the texture region. MTLStorageModeShared allows direct CPU access.
    // Region in texture coordinates: origin is top-left for Metal, while VTK
    // y grows upward. Sample the band [ryMin, ryMax] and flip rows within the
    // crop below so row 0 of the output is VTK yMin.
    const int texYMin = texH - 1 - ryMax;
    MTLRegion region = MTLRegionMake2D(rxMin, texYMin, rw, rh);
    std::vector<uint32_t> texData(rw * rh * 4);
    [idsTex getBytes:texData.data()
         bytesPerRow:rw * 4 * sizeof(uint32_t)
        fromRegion:region
       mipmapLevel:0];

    // Output format: 4 components per pixel: {CellId, PropId, CompositeId, ProcessId}.
    for (int y = 0; y < height; ++y)
    {
      const int vtkY = yMin + y;
      if (vtkY < ryMin || vtkY > ryMax)
      {
        continue; // out-of-texture rows are already zero-filled.
      }
      const int srcRow = ryMax - vtkY; // flipped texture row within the crop
      for (int x = 0; x < width; ++x)
      {
        const int vtkX = xMin + x;
        if (vtkX < rxMin || vtkX > rxMax)
        {
          continue;
        }
        const int srcIdx = (srcRow * rw + (vtkX - rxMin)) * 4;
        const int dstIdx = (y * width + x) * 4;
        dst[dstIdx + 0] = texData[srcIdx + 0]; // cell_id
        dst[dstIdx + 1] = texData[srcIdx + 1]; // prop_id
        dst[dstIdx + 2] = texData[srcIdx + 2]; // composite_id
        dst[dstIdx + 3] = texData[srcIdx + 3]; // process_id
      }
    }
  }
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::ReadColorCopyData(
  int x, int y, int width, int height, int ncomp, void* dest, bool topDown)
{
#ifndef VTK_METAL_ENABLE_COLOR_READBACK
  (void)x;
  (void)y;
  (void)width;
  (void)height;
  (void)ncomp;
  (void)dest;
  (void)topDown;
  return 0;
#else
  if (!dest)
  {
    return 0;
  }

  @autoreleasepool
  {
    id<MTLTexture> colorTex = (__bridge id<MTLTexture>)(
      this->ColorReadbackFromOffscreen ? this->OffscreenColorTexture : this->ColorCopyTexture);
    if (!colorTex)
    {
      return 0;
    }

    // Clamp to texture bounds
    int texW = static_cast<int>(colorTex.width);
    int texH = static_cast<int>(colorTex.height);
    int xMin = std::max(0, x);
    int yMin = std::max(0, y);
    int xMax = std::min(texW - 1, x + width - 1);
    int yMax = std::min(texH - 1, y + height - 1);

    int w = xMax - xMin + 1;
    int h = yMax - yMin + 1;
    if (w <= 0 || h <= 0)
    {
      return 0;
    }

    // Wait for the frame whose blit wrote ColorCopyTexture to finish before
    // reading it back (getBytes would otherwise race the GPU).
    this->WaitForCompletion();

    // The requested rect uses VTK window coordinates (origin at the lower
    // left, y up), but the texture is top-origin (texture row 0 is the top of
    // the framebuffer). A VTK row vtkY maps to texture row (texH-1-vtkY), so
    // the contiguous texture region holding the rect's rows runs from
    // (texH-1)-(yMin+h-1) to (texH-1)-yMin, in reverse row order. Read that
    // region, then emit rows bottom-up so output row 0 is the rect's bottom
    // (VTK convention), matching vtkOpenGLRenderWindow::GetPixelData.
    const int firstTexRow = (texH - 1) - (yMin + h - 1);
    MTLRegion region = MTLRegionMake2D(xMin, firstTexRow, w, h);
    std::unique_ptr<uint8_t[]> texData(new uint8_t[static_cast<size_t>(w) * h * 4]);
    [colorTex getBytes:texData.get()
           bytesPerRow:w * 4
            fromRegion:region
           mipmapLevel:0];

    // Copy into the output array with BGRA → RGB(A) channel conversion.
    // Keep the loop specialized on component count and row direction so the
    // compiler can optimize the common full-frame cases.
    unsigned char* out = static_cast<unsigned char*>(dest);
    if (ncomp == 4)
    {
      for (int row = 0; row < h; ++row)
      {
        const int srcRow = topDown ? row : (h - 1 - row);
        const uint8_t* src = &texData[static_cast<size_t>(srcRow) * w * 4];
        unsigned char* dst = out + static_cast<size_t>(row) * w * 4;
        for (int col = 0; col < w; ++col)
        {
          const uint8_t* s = src + static_cast<size_t>(col) * 4;
          unsigned char* d = dst + static_cast<size_t>(col) * 4;
          d[0] = s[2];
          d[1] = s[1];
          d[2] = s[0];
          d[3] = s[3];
        }
      }
    }
    else
    {
      for (int row = 0; row < h; ++row)
      {
        const int srcRow = topDown ? row : (h - 1 - row);
        const uint8_t* src = &texData[static_cast<size_t>(srcRow) * w * 4];
        unsigned char* dst = out + static_cast<size_t>(row) * w * 3;
        for (int col = 0; col < w; ++col)
        {
          const uint8_t* s = src + static_cast<size_t>(col) * 4;
          unsigned char* d = dst + static_cast<size_t>(col) * 3;
          d[0] = s[2];
          d[1] = s[1];
          d[2] = s[0];
        }
      }
    }
    return 1;
  }
#endif
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::ReadColorCopyDataBGRA(
  int x, int y, int width, int height, void* dest)
{
#ifndef VTK_METAL_ENABLE_COLOR_READBACK
  (void)x;
  (void)y;
  (void)width;
  (void)height;
  (void)dest;
  return 0;
#else
  if (!dest || width <= 0 || height <= 0)
  {
    return 0;
  }

  @autoreleasepool
  {
    id<MTLTexture> colorTex = (__bridge id<MTLTexture>)(
      this->ColorReadbackFromOffscreen ? this->OffscreenColorTexture : this->ColorCopyTexture);
    if (!colorTex)
    {
      return 0;
    }

    const int texW = static_cast<int>(colorTex.width);
    const int texH = static_cast<int>(colorTex.height);
    if (x < 0 || y < 0 || x + width > texW || y + height > texH)
    {
      return 0;
    }

    this->WaitForCompletion();

    // The requested rect uses VTK window coordinates (bottom-left origin),
    // while the texture is top-origin. Read the contiguous region directly
    // into the destination (no intermediate staging vector and no channel
    // conversion), then reverse the rows in place to VTK's bottom-up order.
    const int firstTexRow = (texH - 1) - (y + height - 1);
    MTLRegion region = MTLRegionMake2D(x, firstTexRow, width, height);
    const size_t rowBytes = static_cast<size_t>(width) * 4;
    unsigned char* out = static_cast<unsigned char*>(dest);
    [colorTex getBytes:out bytesPerRow:rowBytes fromRegion:region mipmapLevel:0];

    for (int row = 0; row < height / 2; ++row)
    {
      unsigned char* first = out + static_cast<size_t>(row) * rowBytes;
      unsigned char* last = out + static_cast<size_t>(height - 1 - row) * rowBytes;
      std::swap_ranges(first, first + rowBytes, last);
    }
    return 1;
  }
#endif
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetBGRAPixelData(
  int x1, int y1, int x2, int y2, unsigned char* data)
{
  if (!data)
  {
    return 0;
  }
  const int x_low = std::min(x1, x2);
  const int x_hi = std::max(x1, x2);
  const int y_low = std::min(y1, y2);
  const int y_hi = std::max(y1, y2);
  const int width = (x_hi - x_low) + 1;
  const int height = (y_hi - y_low) + 1;
  if (width <= 0 || height <= 0)
  {
    return 0;
  }
  return this->ReadColorCopyDataBGRA(x_low, y_low, width, height, data);
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetPixelDataInto(
  int x1, int y1, int x2, int y2, unsigned char* data, int components, bool topDown)
{
  if (!data || (components != 3 && components != 4))
  {
    return 0;
  }
  const int x_low = std::min(x1, x2);
  const int x_hi = std::max(x1, x2);
  const int y_low = std::min(y1, y2);
  const int y_hi = std::max(y1, y2);
  const int width = (x_hi - x_low) + 1;
  const int height = (y_hi - y_low) + 1;
  if (width <= 0 || height <= 0)
  {
    return 0;
  }
  return this->ReadColorCopyData(x_low, y_low, width, height, components, data, topDown);
}

//------------------------------------------------------------------------------
unsigned char* vtkMetalRenderWindow::GetPixelData(
  int x1, int y1, int x2, int y2, int front, int right)
{
  (void)front;
  (void)right;

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;

  unsigned char* data = new unsigned char[width * height * 3];
  if (!this->ReadColorCopyData(x_low, y_low, width, height, 3, data))
  {
    // No color-copy texture available (e.g. no frame rendered yet): return a
    // zeroed image rather than null so callers can still consume the buffer.
    std::fill(data, data + width * height * 3, 0);
  }
  return data;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetPixelData(
  int x1, int y1, int x2, int y2, int front, vtkUnsignedCharArray* data, int right)
{
  (void)front;
  (void)right;

  if (!data)
  {
    return 0;
  }

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  int size = 3 * width * height;

  data->SetNumberOfComponents(3);
  data->SetNumberOfValues(size);

  if (!this->ReadColorCopyData(x_low, y_low, width, height, 3, data->GetPointer(0)))
  {
    std::fill(data->GetPointer(0), data->GetPointer(0) + size, 0);
    return 0;
  }
  return 1;
}

//------------------------------------------------------------------------------
unsigned char* vtkMetalRenderWindow::GetRGBACharPixelData(
  int x1, int y1, int x2, int y2, int front, int right)
{
  (void)front;
  (void)right;

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;

  unsigned char* data = new unsigned char[width * height * 4];
  if (!this->ReadColorCopyData(x_low, y_low, width, height, 4, data))
  {
    std::fill(data, data + width * height * 4, 0);
  }
  return data;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetRGBACharPixelData(
  int x1, int y1, int x2, int y2, int front, vtkUnsignedCharArray* data, int right)
{
  (void)front;
  (void)right;

  if (!data)
  {
    return 0;
  }

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  int size = 4 * width * height;

  data->SetNumberOfComponents(4);
  data->SetNumberOfValues(size);

  if (!this->ReadColorCopyData(x_low, y_low, width, height, 4, data->GetPointer(0)))
  {
    std::fill(data->GetPointer(0), data->GetPointer(0) + size, 0);
    return 0;
  }
  return 1;
}

//------------------------------------------------------------------------------
float* vtkMetalRenderWindow::GetRGBAPixelData(int x1, int y1, int x2, int y2, int front, int right)
{
  (void)front;
  (void)right;

  vtkNew<vtkUnsignedCharArray> rgba;
  if (!this->GetRGBACharPixelData(x1, y1, x2, y2, front, rgba, right))
  {
    return nullptr;
  }

  const vtkIdType n = rgba->GetNumberOfValues();
  float* data = new float[n];
  const unsigned char* src = rgba->GetPointer(0);
  const float inv = 1.0f / 255.0f;
  for (vtkIdType i = 0; i < n; ++i)
  {
    data[i] = src[i] * inv;
  }
  return data;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetRGBAPixelData(
  int x1, int y1, int x2, int y2, int front, vtkFloatArray* data, int right)
{
  (void)front;
  (void)right;

  if (!data)
  {
    return 0;
  }

  vtkNew<vtkUnsignedCharArray> rgba;
  if (!this->GetRGBACharPixelData(x1, y1, x2, y2, front, rgba, right))
  {
    return 0;
  }

  const vtkIdType n = rgba->GetNumberOfValues();
  data->SetNumberOfComponents(4);
  data->SetNumberOfValues(n);
  const unsigned char* src = rgba->GetPointer(0);
  float* dst = data->GetPointer(0);
  const float inv = 1.0f / 255.0f;
  for (vtkIdType i = 0; i < n; ++i)
  {
    dst[i] = src[i] * inv;
  }
  return 1;
}

//------------------------------------------------------------------------------
void vtkMetalRenderWindow::ReleaseRGBAPixelData(float* data)
{
  delete[] data;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetColorBufferSizes(int* rgba)
{
  if (rgba == nullptr)
  {
    return 0;
  }

  // The drawable, the multisample color attachment, and the color-copy
  // texture are all BGRA8Unorm (8 bits per channel).
  rgba[0] = 8;
  rgba[1] = 8;
  rgba[2] = 8;
  rgba[3] = 8;
  return 1;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetDepthBufferSize()
{
  // The depth attachment (and the multisampled depth attachment) are created
  // as Depth32Float (see RecreateDepthTexture), so the effective precision is
  // 32 bits. Returning 0 (the vtkRenderWindow default) makes vtkRenderer use a
  // coarser NearClippingPlaneTolerance (0.01 instead of 0.001), which pushes
  // the near clipping plane ~10x further from the eye and shifts the
  // camera-inside near-plane-clipped ray starts.
  return 32;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::WritePixelData(
  int x_low, int y_low, int width, int height, int ncomp, const unsigned char* data)
{
  if (!this->Initialized)
  {
    this->Initialize();
  }
  if (!this->Initialized)
  {
    return 0;
  }

  id<MTLDevice> device = (__bridge id<MTLDevice>)this->MetalDevice;
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)this->MetalQueue;
  if (!device || !queue)
  {
    return 0;
  }

  @autoreleasepool
  {
    // Convert the bottom-up VTK RGB(A) image into a top-origin BGRA staging
    // texture (matching the drawable and the color-copy texture formats so a
    // plain blit preserves the bytes).
    MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                         width:(NSUInteger)width
                                                        height:(NSUInteger)height
                                                     mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> staging = [device newTextureWithDescriptor:desc];
    if (!staging)
    {
      return 0;
    }

    const NSUInteger bpr = (NSUInteger)width * 4;
    std::vector<uint8_t> bgra(bpr * (NSUInteger)height);
    for (int row = 0; row < height; ++row)
    {
      // VTK row 0 is the bottom row (y_low) while the texture is top-origin,
      // so the row order is flipped here.
      const unsigned char* src = data + static_cast<size_t>(row) * width * ncomp;
      uint8_t* dst = bgra.data() + static_cast<size_t>(height - 1 - row) * bpr;
      for (int col = 0; col < width; ++col)
      {
        const unsigned char* s = src + static_cast<size_t>(col) * ncomp;
        uint8_t* d = dst + static_cast<size_t>(col) * 4;
        d[0] = s[2]; // B
        d[1] = s[1]; // G
        d[2] = s[0]; // R
        d[3] = (ncomp == 4) ? s[3] : 255; // A
      }
    }
    [staging replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:bgra.data()
               bytesPerRow:bpr];

    if (!this->AcquireDrawable())
    {
      [staging release];
      return 0;
    }
    id<CAMetalDrawable> drawable = (__bridge id<CAMetalDrawable>)this->CurrentDrawable;
    id<MTLTexture> drawableTex = drawable.texture;

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    commandBuffer.label = @"VTK SetPixelData";

    MTLOrigin destOrigin = MTLOriginMake((NSUInteger)x_low, (NSUInteger)y_low, 0);
    MTLSize srcSize = MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1);

    // A framebuffer-only drawable texture can only be a render target; skip
    // the drawable write (and the present) in that case so the blit never
    // asserts. The color-copy texture is still updated below.
    const bool canWriteDrawable = !drawableTex.framebufferOnly;
    if (canWriteDrawable)
    {
      id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
      blit.label = @"VTK SetPixelData Copy to Drawable";
      [blit copyFromTexture:staging
                sourceSlice:0
                sourceLevel:0
               sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:srcSize
                  toTexture:drawableTex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:destOrigin];
      [blit endEncoding];
    }

#ifdef VTK_METAL_ENABLE_COLOR_READBACK
    id<MTLTexture> colorReadbackTex = (__bridge id<MTLTexture>)(
      this->ColorReadbackFromOffscreen ? this->OffscreenColorTexture : this->ColorCopyTexture);
    if (colorReadbackTex && this->GetColorReadbackEnabled())
    {
      id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
      blit.label = @"VTK SetPixelData Copy to Readback";
      [blit copyFromTexture:staging
                sourceSlice:0
                sourceLevel:0
               sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:srcSize
                  toTexture:colorReadbackTex
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:destOrigin];
      [blit endEncoding];
    }
#endif

    if (canWriteDrawable && !this->DrawablePresented)
    {
      [commandBuffer presentDrawable:drawable];
      this->DrawablePresented = true;
    }
    [commandBuffer commit];

    // Keep the read-back sync anchored on this buffer so a subsequent
    // GetPixelData waits for the composite copy to complete.
    this->SetCurrentCommandBuffer((__bridge void*)commandBuffer);
    // The command buffer retains the staging texture until it completes.
    [staging release];
    return 1;
  }
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::SetPixelData(
  int x1, int y1, int x2, int y2, unsigned char* data, int front, int right)
{
  (void)front;
  (void)right;

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  if (!data || width <= 0 || height <= 0)
  {
    return 0;
  }
  return this->WritePixelData(x_low, y_low, width, height, 3, data);
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::SetPixelData(
  int x1, int y1, int x2, int y2, vtkUnsignedCharArray* data, int front, int right)
{
  if (!data)
  {
    return 0;
  }
  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);
  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  int size = 3 * width * height;
  if (data->GetMaxId() + 1 != size)
  {
    vtkErrorMacro("Buffer is of wrong size.");
    return 0;
  }
  return this->WritePixelData(x_low, y_low, width, height, 3, data->GetPointer(0));
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::SetRGBACharPixelData(
  int x1, int y1, int x2, int y2, unsigned char* data, int front, int blend, int right)
{
  (void)front;
  (void)blend;
  (void)right;

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  if (!data || width <= 0 || height <= 0)
  {
    return 0;
  }
  return this->WritePixelData(x_low, y_low, width, height, 4, data);
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::SetRGBACharPixelData(
  int x1, int y1, int x2, int y2, vtkUnsignedCharArray* data, int front, int blend, int right)
{
  if (!data)
  {
    return 0;
  }
  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);
  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  int size = 4 * width * height;
  if (data->GetMaxId() + 1 != size)
  {
    vtkErrorMacro("Buffer is of wrong size.");
    return 0;
  }
  return this->WritePixelData(x_low, y_low, width, height, 4, data->GetPointer(0));
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::ReadDepthCopyData(int x, int y, int width, int height, float* dest)
{
#ifndef VTK_METAL_ENABLE_COLOR_READBACK
  (void)x;
  (void)y;
  (void)width;
  (void)height;
  (void)dest;
  return 0;
#else
  if (!dest)
  {
    return 0;
  }

  @autoreleasepool
  {
    id<MTLTexture> depthTex = (__bridge id<MTLTexture>)this->DepthCopyTexture;
    if (!depthTex)
    {
      return 0;
    }

    int texW = static_cast<int>(depthTex.width);
    int texH = static_cast<int>(depthTex.height);
    int xMin = std::max(0, x);
    int yMin = std::max(0, y);
    int xMax = std::min(texW - 1, x + width - 1);
    int yMax = std::min(texH - 1, y + height - 1);

    int w = xMax - xMin + 1;
    int h = yMax - yMin + 1;
    if (w <= 0 || h <= 0)
    {
      return 0;
    }

    // Wait for the frame whose copy wrote DepthCopyTexture to finish before
    // reading it back (getBytes would otherwise race the GPU).
    this->WaitForCompletion();

    // The requested rect uses VTK window coordinates (origin at the lower
    // left, y up), but the texture is top-origin (texture row 0 is the top of
    // the framebuffer), so read the flipped region and emit rows bottom-up.
    const int firstTexRow = (texH - 1) - (yMin + h - 1);
    MTLRegion region = MTLRegionMake2D(xMin, firstTexRow, w, h);
    std::vector<float> texData(w * h);
    [depthTex getBytes:texData.data() bytesPerRow:w * sizeof(float) fromRegion:region mipmapLevel:0];

    for (int row = 0; row < h; ++row)
    {
      const int vtkRow = yMin + row;
      const int srcRow = (yMin + h - 1) - vtkRow; // rows are reversed in the texture
      std::copy(&texData[srcRow * w], &texData[srcRow * w] + w, dest + row * w);
    }
    return 1;
  }
#endif
}

//------------------------------------------------------------------------------
float* vtkMetalRenderWindow::GetZbufferData(int x1, int y1, int x2, int y2)
{
  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;

  float* data = new float[width * height];
  if (!this->ReadDepthCopyData(x_low, y_low, width, height, data))
  {
    std::fill(data, data + width * height, 0.0f);
  }
  return data;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetZbufferData(int x1, int y1, int x2, int y2, float* z)
{
  if (!z)
  {
    return 0;
  }

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;

  if (!this->ReadDepthCopyData(x_low, y_low, width, height, z))
  {
    std::fill(z, z + width * height, 0.0f);
    return 0;
  }
  return 1;
}

//------------------------------------------------------------------------------
int vtkMetalRenderWindow::GetZbufferData(int x1, int y1, int x2, int y2, vtkFloatArray* z)
{
  if (!z)
  {
    return 0;
  }

  int x_low = std::min(x1, x2);
  int x_hi = std::max(x1, x2);
  int y_low = std::min(y1, y2);
  int y_hi = std::max(y1, y2);

  int width = (x_hi - x_low) + 1;
  int height = (y_hi - y_low) + 1;
  int size = width * height;

  z->SetNumberOfComponents(1);
  z->SetNumberOfValues(size);

  if (!this->ReadDepthCopyData(x_low, y_low, width, height, z->GetPointer(0)))
  {
    std::fill(z->GetPointer(0), z->GetPointer(0) + size, 0.0f);
    return 0;
  }
  return 1;
}

VTK_ABI_NAMESPACE_END
