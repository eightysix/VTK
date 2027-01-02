# Over-2048 Volume Support: Discussion and Plan

Status: design proposal, not implemented.
Scope: `vtkMetalImageResliceMapper` and `vtkMetalGPUVolumeRayCastMapper`.

## Problem

Both Metal volume mappers currently upload the complete input volume as a
single `MTLTextureType3D`:

- `vtkMetalImageResliceMapper::IsGPUCompatible` rejects any input dimension
  above 2048 and falls back to the CPU `vtkImageResliceMapper` implementation.
- `vtkMetalGPUVolumeRayCastMapper::CreateGlobalVolumeTexture` creates one
  `NewTexture3D` of the full input dimensions. `IsRenderSupported` returns 1
  unconditionally, and if texture creation fails `GPURender` returns after
  logging an error; there is no CPU/OpenGL fallback inside that mapper.
- `vtkMetalGPUVolumeRayCastMapper::SetPartitions` is only an occupancy-grid /
  traversal optimization. It does not split the volume into multiple textures.

Apple GPUs cap 3D texture width, height, and depth at 2048 (Metal Feature Set
Tables). Volumes such as a 512 x 512 x 2500 study therefore fail the GPU path
even though the data is small enough to fit in memory, and very large volumes
also risk exhausting GPU memory before the dimension limit is reached.

The same gap exists in both mappers, so a solution should share the layout,
upload, residency, and shader-selection machinery.

## Goals

- Render volumes with any axis > 2048 on Metal without silent rendering loss.
- Keep the existing single-texture fast path for dimensions <= 2048.
- Support both reslice/MPR (camera-facing slices, slabs, orientations) and
  volume ray casting (MIP, MinIP, mean, composite, multi-component).
- Keep hardware trilinear filtering where possible; avoid seams at chunk and
  tile boundaries.
- Reduce / bound GPU memory for large studies and support streaming or lazy
  residency where the device and OS allow it.
- Preserve parity with the CPU reslice path and the OpenGL volume path at
  seams, nonzero extents, all slab modes, and all orientations.
- Fail gracefully when a device/format/OS feature is unavailable.

## Metal Constraints and Research

- **3D texture limit:** 2048 per dimension on Apple GPU families.
- **Sparse textures do not raise that limit.** They manage residency of tiles
  and mip levels inside a texture. The Apple sample uses a 16K **2D** texture;
  3D sparse textures still have the 2048 extent cap.
- **Sparse 3D sampling is supported:** `sparse_sample` overloads exist for
  `texture3d` (Metal 2.2+ iOS / Metal 2.3+ macOS in the MSL specification).
- **Sparse texture requirements:** Apple6 or newer (`supportsFamily(.apple6)`),
  a sparse heap (`MTLHeap` sparse type), explicit map/unmap through a resource
  state command encoder, and access counters for LRU/streaming. The Apple
  sample targets iOS 17 / macOS 14 APIs, so availability guards and fallback
  are required for older deployment targets.
- **Sparse texture shape:** sparse textures have a device-defined sparse tile
  / page granularity and a mipmap tail that must stay resident. Nonresident
  samples must be handled explicitly (`sparse_sample`, `resident()`, fallback
  with `min_lod_clamp` to a resident lower mip) or skipped.
- **Texture best practices:** private storage for GPU-only textures, shared
  staging buffer + blit upload, minimal `MTLTextureUsage` flags, no
  `ShaderWrite` on sampled textures when lossless GPU bandwidth compression is
  wanted, `allowGPUOptimizedContents`, avoid per-frame CPU/GPU synchronization,
  reuse staging buffers, and budget against available memory.
- **2D atlas alternative:** 2D/2D-array textures have much larger limits
  (e.g. 16384 2D, 2048 array layers), but a 3D brick in a 2D atlas needs
  manual trilinear filtering (8 taps). That is acceptable as a possible
  reslice fallback but too expensive for ray casting.

## Options Considered

### 1. Explicit bricking (previous proposal)

Split the volume into app-chosen bricks (e.g. 256^3 or 512^3 core) with a
1-voxel duplicate apron on every side, each stored in its own private 3D
texture. The shader maps a global data coordinate to a brick index and samples
one brick directly with normal hardware trilinear filtering.

Pros:
- No dimension limit; brick grid is arbitrary.
- One normal hardware-filtered sample per reslice fragment/slab sample.
- Works on all Metal Apple families without sparse texture support.
- Predictable memory behavior and portable to older targets.

Cons:
- Must implement brick layout, apron duplication, upload priority, LRU,
  residency masks, and streaming manually.
- Brick-size choice trades streaming granularity against texture/binding count.
- Duplicate boundary voxels and per-brick metadata/object overhead.
- Cross-brick sampling requires careful coordinate/clamp handling to avoid seams.

### 2. Sparse textures (streaming/residency layer)

Keep one 3D texture per <= 2048 chunk and make it a sparse texture backed by a
sparse heap. The driver manages tile residency, access counters expose which
tiles were touched, and the app maps/unmaps tiles in an async update.

Pros:
- Hardware-managed tile layout and filtering across resident tiles inside a
  chunk; no apron duplication inside a chunk.
- Access counters and resource state encoder replace much of the custom
  streaming bookkeeping.
- Mip tail provides a low-resolution resident fallback for unmapped regions.
- Fits Apple's sample architecture (`streaming-large-images-with-metal-sparse-textures`).

Cons:
- Does not lift the 2048 per-dimension limit; still needs a grid of chunk
  textures for >2048 volumes.
- Requires Apple6+, newer OS/runtime APIs, supported texture formats, and a
  sparse heap budget.
- Shader must use `sparse_sample` + `resident()` and fallback logic; the extra
  branch/check can matter in the raycast inner loop (many samples per ray).
- Mip tail/page rounding can add memory overhead; mapping is page-granular and
  may force explicit residency management for raycast tiles.
- More complex startup/teardown and failure handling (heap exhaustion,
  incomplete maps, CPU/GPU synchronization).

### 3. 2D atlas / 2D texture array

Pack volume slices or bricks into 2D textures or 2D texture arrays.

- Rejected as the primary raycast path: no hardware trilinear across slices
  without manual 8-tap filtering; ray marching is sample-throughput bound.
- Could be considered as a reslice-only fallback, but sparse 3D chunks or
  explicit brick textures are preferable.

### 4. Downsample / CPU fallback

Downsample rays or reslice to <= 2048 for interactive rendering, or fall back
to CPU reslice.

- Useful only as a safety net on devices where chunk/sparse allocation fails
  or when APIs are unavailable.
- Not a full-resolution solution; document quality loss if used for raycast.

## Proposed Architecture

Use a two-layer design:

1. **Chunk layer (dimension support):** partition the volume into a grid of
   chunks, each dimension <= 2048 with a 1-voxel overlap/apron at chunk
   boundaries. For dims <= 2048 this is exactly one chunk and keeps the current
   fast path. For typical > 2048 studies (e.g. 512 x 512 x 3000) this is two
   chunks along one axis. For a 2 x 2 x 2 grid, support up to 4096 per axis
   with fixed texture slots; larger grids use an argument buffer / texture
   array or fall back.
2. **Residency layer (memory/streaming):** when sparse 3D textures are
   supported on the device/OS/format, create each chunk as a sparse 3D texture
   on a sparse heap and stream tiles with access counters + LRU. Otherwise use
   dense private chunk textures (or explicit bricking if memory requires it).

### Chunk layout

- Chunk size: start with 512^3 core (or 256^3 if streaming granularity is the
  priority) and include a 1-voxel halo on all interior sides.
- Store global origin, allocated dimensions, valid core range, scalar min/max,
  texture handle, and residency state per chunk in a small CPU/GPU metadata
  table.
- Generate overlap voxels on upload; do not rely on duplicated texture storage
  for chunks that are not needed.
- Shader selects a chunk from the global data coordinate before sampling. The
  chunk selection must use the core coordinate rather than interpolated
  coordinate to guarantee that all 8 trilinear neighbors are present in the
  chosen chunk's halo. At chunk seams the halo duplicates the neighbor core.

### Reslice mapper

- For each fragment/slab sample compute global data coordinate -> chunk index
  and local coordinate; sample the selected chunk.
- Dense chunk fast path: one normal `sample` call with hardware trilinear.
- Sparse chunk path: `sparse_sample`; if not resident, either use a resident
  lower mip via `min_lod_clamp` or return transparent/clamp as appropriate.
  Keep the existing CPU fallback for unsupported/missing chunks.
- The current single-texture path remains unchanged for <= 2048 volumes; > 2048
  enables chunk selection. Textures remain private, read-only, minimally
  flagged, and uploaded via shared staging + blit.
- Existing float `R16Unorm` compaction applies per chunk before upload; ensure
  the global quantization range is shared across all chunks (not computed
  independently per chunk) so seams do not show a step change.

### Raycast mapper

- Need the highest sample throughput; prefer normal `sample` on dense chunk
  textures. Bind chunks through fixed 3D texture slots for the common 2-chunk
  case, or argument buffers for a larger grid; specialize the pipeline per
  chunk layout where practical to avoid per-sample dynamic texture selection.
- For sparse chunks, test `sparse_sample` overhead inside the march. If too
  expensive, maintain a coarse resident-chunk/tile mask in a buffer and skip
  unmapped regions using existing macrocell occupancy/min-max data, or sample
  with an explicit lower LOD while a tile is being mapped.
- Cross-chunk rays must map each march sample to the right chunk; use the
  same halo rule and test rays crossing seams along all axes, including
  oblique cameras.
- Reuse existing min-max/occupancy acceleration per chunk; empty chunks may
  remain unmapped entirely.

### Upload and streaming

- All CPU -> GPU copies use a shared staging buffer (or heap-allocated staging
  buffers) and a blit command encoder; no shared texture storage for sampled
  chunks.
- Upload chunks/tiles asynchronously where possible; order mapping after blit
  completion and update residency metadata only after the copy is complete.
- Do not enable `MTLTextureUsageShaderWrite` on sampled textures; if GPU
  conversion is needed (e.g. int-to-float), convert into a temporary resource
  and blit, or convert on CPU during staging, to preserve lossless bandwidth
  compression.
- Use `allowGPUOptimizedContents = YES` and minimal usage flags. Keep mipmaps
  only if needed for sparse fallback/raycast LOD; account for the 3D mip tail.
- Budget GPU memory with heap size limits and `os_proc_available_memory`;
  prioritize chunks by camera frustum, transfer-function occupancy, and
  existing min-max data. Reuse staging buffers across frames; avoid waiting
  for GPU completion in the render loop except when required for correctness.
- Sparse texture updates should follow the Apple sample pattern: access
  counter snapshot -> map/unmap resource state encoder -> staging blit ->
  completion handler/async queue -> residency buffer update. Keep a small
  number of frames in flight and guard against unmapping tiles still used by
  pending frames.

### Capability probing and fallback chain

1. If all dims <= 2048: current dense single-texture path (fast path).
2. If > 2048: dense chunk grid (private 3D textures).
3. If sparse 3D textures supported and format/heap usable: sparse chunk
   residency + streaming.
4. If sparse unavailable or heap/mapping fails: dense chunk grid or explicit
   brick fallback; for reslice -> CPU fallback; for raycast -> capped proxy or
   existing fallback path with a visible warning rather than silent blank
   output.
5. Never advertise `IsRenderSupported == 1` for a configuration that cannot
   allocate its path; revisit the raycast mapper's unconditional return.

## Shared Implementation Shape

Prefer one shared Metal helper rather than duplicating layout/upload/streaming
logic in both mappers:

- `volume chunk layout` utility: computes chunk grid, origins, halos, and valid
  ranges from input dims/extent.
- `volume chunk texture set`: owns private/sparse textures, stage uploads,
  mapping/unmapping, and per-chunk min/max.
- Shader-side uniform/argument-buffer layout for chunk metadata and selection
  helpers.
- Per-mapper policy: reslice uses one selected chunk per sample; raycast uses
  chunk selection per march step plus occupancy skipping.

## Tests and Validation

Add targeted tests before enabling by default:

- **Grid/layout unit tests:** <= 2048 stays single-texture; dims just over
  2048 split on the correct axis; multiple axes > 2048; nonzero extents and
  negative spacing; odd dimensions and chunk-boundary voxels.
- **Reslice parity:** compare chunked dense output against single-texture GPU
  and CPU output for axial/coronal/sagittal/oblique orientations, all slab
  modes, BorderOn, JumpToNearestSlice, scalar shift/scale, LUT/CTF/indexed
  LUT, and float compaction across seam planes. Check no visible seam and
  pixel-level error bounds.
- **Raycast parity:** synthetic volume > 2048 on one axis; compare against
  OpenGL CPU/reference at cameras crossing X/Y/Z seams and oblique views, all
  blend modes, transfer functions, and empty/occupied chunks. Verify blank/
  missing chunks never silently render.
- **Sparse residency tests:** forced small heap to exercise map/unmap/LRU,
  nonresident fallback mip, async completion ordering, frame-in-flight
  protection, format availability checks, and graceful fallback when sparse
  support/OS API is unavailable.
- **Memory/benchmark:** extend `metal_bench.py` with > 2048 volume cases
  (reslice and raycast), report Metal GPU allocated size and host RSS, and
  record a baseline; ensure <= 2048 cases do not regress.
- **Device validation:** run on physical Apple-silicon iOS hardware as well as
  macOS; verify `supportsFamily(.apple6)`, sparse heap limits, and memory
  pressure behavior.

## Rollout Plan

1. **Design/probe:** confirm sparse texture format/availability constraints
   on target OS versions, measure sparse `sparse_sample` cost in raycast, and
   validate chunk metadata/argument-buffer binding limits.
2. **Shared chunk helper + reslice dense chunk grid:** implement > 2048
   support without sparse first; add seam/parity tests and reslice benchmark
   cases.
3. **Reslice sparse residency:** add sparse heap/texture path where supported,
   fallback mip/residency handling, async upload and memory budget; keep dense
   chunks/CPU fallback.
4. **Raycast dense chunk grid:** integrate chunk selection into raycast
   shader/pipelines; validate seam-crossing rays and occupancy skip; benchmark
   cost vs single texture.
5. **Raycast sparse/streaming (if measurement supports it):** add sparse path
   or explicit resident-mask approach; otherwise retain dense chunk grid and
   implement explicit memory tiering.
6. **Documentation/baseline:** update mapper docs, extend benchmark baseline,
   and document device/OS/format fallback behavior.

## Open Questions / Risks

- Exact max dimensions and sparse format support for `R16Unorm`, `R32Float`,
  `R8Unorm`, RGBA formats, and 3D sparse textures across Apple GPU families.
- Whether `sparse_sample` per ray-march step is affordable on raycast; may
  need a dense-chunk fast path or explicit residency bitmask.
- Argument-buffer texture-array/dynamic-indexing limits vs fixed texture
  slots; choose based on target GPU families and practical chunk counts.
- Mip tail and page-rounding memory overhead vs explicit brick apron overhead.
- VTK minimum iOS/macOS deployment targets vs sparse API availability; guard
  every sparse call and keep non-sparse fallback.
- Interaction with existing single-texture float compaction: quantization
  range must be global across chunks.
- Benchmark stability and baseline policy for > 2048 cases; avoid regressing
  the current <= 2048 fast path.

## References

- Apple: [Streaming large images with Metal sparse textures](https://developer.apple.com/documentation/metal/streaming-large-images-with-metal-sparse-textures)
- Apple: [Managing sparse texture memory](https://developer.apple.com/documentation/metal/managing-sparse-texture-memory)
- Apple: [Assigning memory to sparse textures](https://developer.apple.com/documentation/metal/assigning-memory-to-sparse-textures)
- Apple: [Optimizing texture data](https://developer.apple.com/documentation/metal/optimizing-texture-data)
- Apple: [Copying data to a private resource](https://developer.apple.com/documentation/metal/copying-data-to-a-private-resource)
- Apple: [Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
- Apple: [Reducing the memory footprint of Metal apps](https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps)
- Code:
  - `Rendering/Metal/vtkMetalImageResliceMapper.mm`
    (`IsGPUCompatible`, `RenderGPU`)
  - `Rendering/Metal/vtkMetalGPUVolumeRayCastMapper.mm`
    (`NewTexture3D`, `CreateGlobalVolumeTexture`, `IsRenderSupported`,
    `GPURender`)
  - `Rendering/Metal/Shaders/MetalShaders.metal`
  - `Rendering/Metal/Testing/Cxx/TestMetalImageReslice.cxx`
  - `Rendering/Metal/Testing/Cxx/TestMetalScenes.h`
  - `Rendering/Metal/Testing/metal_bench.py`
