# Metal Volume Mapper: Camera Far-Clip Parity Plan

SPDX-FileCopyrightText: Copyright (c) Ken Martin, Will Schroeder, Bill Lorensen
SPDX-License-Identifier: BSD-3-Clause

Status: proposed (not implemented)
Scope: `vtkMetalGPUVolumeRayCastMapper` and
`Rendering/Metal/Shaders/MetalShaders.metal`.

## Why this matters

The OpenGL GPU volume mapper honors the camera near/far clipping range even
when there is no opaque geometry to write depth:

- Near: `vtkOpenGLGPUVolumeRayCastMapper::vtkInternal::RenderVolumeGeometry`
  clips the proxy box against the near frustum plane when the camera is
  inside the volume (see `IsCameraInside`).
- Far: `vtkVolumeShaderComposer.h::TerminationInit` samples the depth buffer
  at every fragment and unconditionally projects that depth value back through
  the inverse projection to obtain `g_rayTermination`. A cleared depth value
  of `1.0` therefore resolves to the camera far plane, so the march stops at
  the far clipping plane.

This makes a tight camera clipping range usable as a slab bound: setting
`near = focalDistance - slab/2` and `far = focalDistance + slab/2` limits the
volume ray segment to a thin slab centered on the focal point. The
`gpumpr` prototype in Eyesight used exactly this to draw MPR slabs (including
slab MIP) via `vtkGPUVolumeRayCastMapper` blend modes without a custom shader.

The Metal mapper in this fork currently has only half of that parity:

- Near plane: implemented. `IsCameraInside` tests the near frustum plane
  (`vtkMetalGPUVolumeRayCastMapper.mm`), `UseCameraInsideNearClip` carries the
  near plane in volume-normalized space, and `setupVolumeRay` clamps the ray
  entry (`MetalShaders.metal`, `fc_useCameraInside`).
- Far plane: not implemented. `setupVolumeRay` only derives
  `tTerminateMax` from the depth texture when `fc_useDepthTexture` is active
  and `depthSample < 1.0`; a cleared depth value `1.0` is treated as "no
  occluder", so `tTerminateMax = 1e30` and the ray marches to the box exit.
  `DepthKeyActive` is also deliberately disabled when there are no actor
  occluders and for `RenderToImage` (offscreen captures), so the depth path is
  often absent entirely.

Consequences on Metal today when the far clipping plane cuts the volume:

- MIP / MinIP / Average / Additive integrate everything from the near plane to
  the box exit beyond the far plane; the slab thickness is wrong.
- Composite with an opaque transfer function may appear correct only because
  it reaches opacity termination on the first samples.
- Offscreen `RenderToImage` renders have the same mismatch (no depth texture),
  which breaks GL/Metal capture parity for any clipped-far camera.

Normal volume rendering with the far plane beyond the volume is unaffected.

## Parity contract

For any camera and volume, Metal and OpenGL should produce the same result for
the same `vtkCamera` clipping range:

- Rays must not enter before the near plane (already implemented).
- Rays must not march past the far plane, regardless of whether any opaque
  actor is present, whether MSAA is active, or whether rendering is to a
  window or a `RenderToImage` target.
- Existing depth-occlusion termination (opaque geometry in front of the
  volume) must keep working and combine with the far bound as a `min()`.
- Codegen for the common case (far plane beyond the volume) should remain
  unchanged: no per-fragment cost and no new pipeline variant.

## Proposed fix (Option A): specialized far-plane ray clamp

### CPU side (`vtkMetalGPUVolumeRayCastMapper.mm`)

1. Add a far-plane activity check mirroring `IsCameraInside` for the near
   plane. Use the camera's far frustum plane (index 5 of
   `GetFrustumPlanes(GetTiledAspectRatio(), ...)`) against the transformed
   volume bounds and activate when any part of the box is at or beyond the
   far plane. Cases:
   - all corners strictly inside far -> inactive (common VR case);
   - far plane crosses the box -> active;
   - whole box beyond far -> active (rays become invalid and are discarded,
     matching the GL path).
2. Cache the result per frame next to `CameraKeyActive` / `DepthKeyActive`
   and compute it in the same place as the near-plane flag so the pipeline
   key, function constant, and uniform always agree within a frame
   (`BuildVolumePipelines` around the `depthKey` / `cameraKey` locals and the
   `VolumePipelineKey` construction at `vtkMetalGPUVolumeRayCastMapper.mm`
   ~8144-8192, and the uniform fill in `UpdateVolumeUniforms` ~9540-9630) .
3. PSO specialization:
   - Add `fc_useCameraFarClip` (next free function constant id; current
     constants go up to 50).
   - Add the matching bit to the pipeline key. `VolumeFeature_*` uses all 32
     bits, so put it in a free `featureMaskExtra` bit (bit 20 looks unused;
     audit existing uses, noting `segHop` and `depthKey` both currently use
     bit 16 in different paths) or add an explicit field to
     `VolumePipelineKey`.
   - Set the function constant in `BuildVolumePipelines` next to
     `fc_useCameraInside` / `fc_useDepthTexture`.
4. Uniform: reuse the existing padding slot `_padNearClip[0]` (offset 1668)
   for a `float UseCameraFarClip` on both the C++ and MSL structs, keeping
   `VolumeMapperUniforms` size and all existing static_assert offsets intact
   (add a static_assert for the new named field).
5. Keep `DepthKeyActive`, `UseDepthTexture`, and the existing occlusion
   termination logic unchanged.

### Shader side (`MetalShaders.metal`)

Clamp the ray exit in `setupVolumeRay` (shared by proxy, fullscreen, grid,
RTT, selection, and ray-atlas paths) using the same `ndcToVolume` mapping
already used for depth termination:

```metal
if (fc_useCameraFarClip && volumeUniforms.useCameraFarClip > 0.5) {
  float2 ndc = (screenPos / viewportSize) * 2.0 - 1.0;
  float4 farLocal4 = volumeUniforms.ndcToVolume * float4(ndc.x, -ndc.y, 1.0, 1.0);
  float3 farLocal = farLocal4.xyz / farLocal4.w;
  float tFar = dot(farLocal - cameraPos, rayDir);
  tEnd = min(tEnd, tFar);
  if (tEnd <= tStart) return s; // invalid; callers emit transparent
}
```

Details to get right:

- `ndcToVolume` maps NDC z in `[0, 1]` (Metal clip convention; far = `1.0`),
  matching the existing depth-termination code, so this mirrors OpenGL's
  `depth == 1.0 -> far plane` unprojection without a new plane uniform or
  model-transform math. It also stays correct under anisotropic spacing and
  rotated/directed volumes.
- Apply the clamp to the box `t` range before building
  `entryPoint`/`exitPoint`/`totalDist`/`totalBoxT`; the existing mapper
  clipping-plane loop can then trim further. Recompute lengths so all march
  loops (`maxSteps`, slab passes, grid traversal) see the shortened segment.
- Parallel projection: `setupVolumeRay` receives the per-pixel parallel ray
  origin as `cameraPos`; do not assume the eye position. The far point from
  `ndcToVolume` is still valid and `dot(farLocal - cameraPos, rayDir)` gives
  the far bound for that ray. Good for the Eyesight MPR camera, which is
  parallel.
- Keep the existing depth-occlusion `tTerminateMax` computation and take the
  natural `min` via the shortened exit (or explicitly clamp
  `tTerminateMax` too if a path uses it independently of `totalBoxT`).
- Audit all fragment entry points and any compute-side ray setup (for
  example the ray-atlas / segment pre-pass) for a second `RaySetup`
  construction that would bypass `setupVolumeRay`.
- Precision: GL derives the far stop from the depth-buffer value through
  the inverse projection; this proposal derives it analytically from
  `ndcToVolume`. Exact boundary-sample selection may differ by one sample at
  the far edge; validate against existing parity image tolerances and the
  slab tests. No near-plane offset is required for the far plane, but check
  whether the existing `0.001 * (far - near)` near offset implies any
  expected sample phase at the far boundary.

## Performance and regression analysis

Common case (far plane beyond the volume; ordinary VR):

- CPU: one extra 8-corner plane test per frame, negligible.
- GPU: `fc_useCameraFarClip` is false, so the shader block is dead-stripped;
  existing pipelines and codegen are unchanged. No new PSO is compiled.
- Output must be bit-identical to current Metal output.

Far-clip active case (MPR slab, manual camera clipping range, clipped-far
captures):

- CPU/GPU: rays shorten, so rendering gets faster; MIP/MinIP/Average/Additive
  over a thin slab drops from full-volume rays to slab-length rays.
- First use compiles one additional PSO variant (as with any new feature
  constant); switching the camera across the far-cut threshold toggles the
  key and swaps pipelines. Keep the key and the uniform flag derived from the
  same per-frame value to avoid mismatches.

Other scenarios that must be checked:

- Depth-occluded pixels: existing `depthSample < 1.0` termination still
  applies; far clamp is an upper bound and must not override an earlier
  occluder.
- `RenderToImage` offscreen captures and MSAA: `DepthKeyActive` is off there
  today, but the uniform far clamp does not depend on the depth texture, so
  these paths gain correct far clipping (verify no capture regressions for
  cameras whose far plane is beyond the volume: flag false).
- Composite `ClampDepthToBackface` / RTT depth output: shorter rays change the
  exported depth/color only where the far plane cuts the volume; this is the
  intended fix.
- Existing golden/parity tests whose cameras have far planes beyond the
  volume must not change; any such diff is a regression to investigate.
- `VolumeMapperUniforms` layout: both C++ and MSL must be updated together
  with static_asserts and the shader buffer layout tests.

## Alternative (Option B): two mapper clipping planes

Do not add a Metal feature at all; have the caller attach two `vtkPlane`
clipping planes (near and far slab bounds) to the mapper. Both backends
already clip ray entry and exit in the shader:

- OpenGL: `ClippingInit` / `AdjustSampleRangeForClipping`
  (`vtkVolumeShaderComposer.h`).
- Metal: `useClipping` loop in `setupVolumeRay`
  (`MetalShaders.metal` ~4095-4130).

Pros: no Metal parity bug to fix, independent of depth texture / occluders /
RTT / MSAA, no camera side effects. Cons: enables the `useClipping` shader
loop and pipeline variant for all clipped rays, needs clip-plane lifetime
management alongside the existing VR clip plane (`vrClipPlane`), and the
camera clipping range no longer expresses the slab. This was the approach in
the original `gpumpr` commit `83b14366` before it switched to camera
clipping range.

Recommend keeping Option A as the parity fix (camera clipping-range
semantics should match GL) and treating Option B as the low-risk workaround
for the application if needed sooner.

## Validation plan

1. Add a Metal-vs-OpenGL parity scene around `TestMetalGLVisualComparison` /
   `TestMetalVolumeRayCast` (or a dedicated volume mapper test) using a small
   anisotropic volume, with cameras placing the far plane:
   - beyond the volume (baseline; must not differ from current output);
   - cutting the volume, near outside (far-only clip);
   - cutting the volume, both near and far (slab);
   - entirely beyond the volume (empty result).
   Exercise MIP, MinIP, Average, Additive, and Composite; perspective and
   parallel projection; an oblique camera / rotated volume; and
   non-cubic spacing.
2. Verify RTT/offscreen capture (`RenderToImage`) and MSAA modes separately.
3. Measure performance with `TestMetalGLVisualComparison --bench` and
   `Rendering/Metal/Testing/metal_bench.py`:
   - unclipped VR scene: no measurable regression and no extra
     `VolumeFeature`/PSO variant in normal frames;
   - slab-clipped MIP scene: expected speedup over full-volume rays;
   - check first-use PSO compile cost is one-time and cached.
4. Run the existing Metal and volume test suites to catch golden-image or
   layout regressions.

## Open questions

- Confirm the exact desired classification when the whole volume lies beyond
  the far plane (discard all rays vs rely on hardware far clipping of the
  proxy geometry); the clamp should match the GL result in that case too.
- Whether `featureMaskExtra` bit 20 is genuinely unused across all pipeline
  types, or whether `VolumePipelineKey` should get an explicit field.
- Whether any compute-side ray setup (ray atlas / segment pre-pass) needs the
  same clamp for RTT capture parity.
