// SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkIOSMetalRenderWindow.h"

#include "vtkObjectFactory.h"

#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

@interface vtkIOSMetalView : UIView
@end

@implementation vtkIOSMetalView
+ (Class)layerClass
{
  return [CAMetalLayer class];
}
@end

VTK_ABI_NAMESPACE_BEGIN

vtkStandardNewMacro(vtkIOSMetalRenderWindow);

//------------------------------------------------------------------------------
vtkIOSMetalRenderWindow::vtkIOSMetalRenderWindow() = default;

//------------------------------------------------------------------------------
vtkIOSMetalRenderWindow::~vtkIOSMetalRenderWindow()
{
  if (this->ViewId)
  {
    [this->ViewId removeFromSuperview];
    [this->ViewId release];
    this->ViewId = nullptr;
    // MetalLayer holds a retained reference to the view's layer (see
    // GetViewId), released by vtkMetalRenderWindow::Finalize() from the base
    // destructor. Do not clear it here or the retain would leak.
  }
}

//------------------------------------------------------------------------------
void vtkIOSMetalRenderWindow::PrintSelf(ostream& os, vtkIndent indent)
{
  this->Superclass::PrintSelf(os, indent);
  os << indent << "ViewId: " << this->ViewId << "\n";
}

//------------------------------------------------------------------------------
UIView* vtkIOSMetalRenderWindow::GetViewId()
{
  // Create the view on first access
  if (!this->ViewId)
  {
    if (!this->Initialized)
    {
      this->Initialize();
    }

    CGFloat scale = [UIScreen mainScreen].nativeScale;
    const CGFloat pixelW = (this->Size[0] > 0) ? this->Size[0] : 300 * scale;
    const CGFloat pixelH = (this->Size[1] > 0) ? this->Size[1] : 300 * scale;
    CGRect frame = CGRectMake(0, 0, pixelW / scale, pixelH / scale);
    vtkIOSMetalView* view = [[vtkIOSMetalView alloc] initWithFrame:frame];
    [view setOpaque:YES];

    CAMetalLayer* metalLayer = (CAMetalLayer*)[view layer];
    metalLayer.device = (id<MTLDevice>)this->MetalDevice;
    metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    metalLayer.contentsScale = scale;
    metalLayer.drawableSize = CGSizeMake(pixelW, pixelH);
    metalLayer.opaque = YES;
#ifdef VTK_METAL_ENABLE_COLOR_READBACK
    metalLayer.framebufferOnly = NO;
#else
    metalLayer.framebufferOnly = YES;
#endif
    if (this->MetalLayer && this->MetalLayer != (void*)metalLayer)
    {
      [(id)this->MetalLayer release];
    }
    // vtkMetalRenderWindow::Finalize() releases MetalLayer, so retain the
    // view-owned layer to keep ownership balanced.
    this->MetalLayer = (void*)[metalLayer retain];
    this->ViewId = view;
  }
  return this->ViewId;
}

//------------------------------------------------------------------------------
void vtkIOSMetalRenderWindow::SetSize(int width, int height)
{
  this->Superclass::SetSize(width, height);

  if (this->ViewId)
  {
    CGFloat scale = [UIScreen mainScreen].nativeScale;
    CGRect frame = CGRectMake(0, 0, width / scale, height / scale);
    [this->ViewId setFrame:frame];

    CAMetalLayer* layer = (CAMetalLayer*)[this->ViewId layer];
    layer.drawableSize = CGSizeMake(width, height);
  }
}

VTK_ABI_NAMESPACE_END
